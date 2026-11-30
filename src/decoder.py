"""Select a function with Qwen and decode its arguments under JSON constraints."""

import json
import math
import re
import unicodedata
from pathlib import Path
from string import ascii_uppercase
from typing import Any, cast

from pydantic import validate_call

from .models import FunctionDefinition
from .vocab_parser import VocabParser


_JSON_INTEGER = r"-?(?:0|[1-9][0-9]*)"
_MANTISSA = rf"{_JSON_INTEGER}(?:\.[0-9]+)?"
_JSON_NUMBER = rf"{_MANTISSA}(?:[eE][+-]?[0-9]+)?"
_NUMBER_PREFIX = rf"{_JSON_NUMBER}|-?|{_JSON_INTEGER}\.|{_MANTISSA}[eE][+-]?"
_STRING_UNIT = r'(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))'
_STRING_COMPLETE = re.compile(rf'"{_STRING_UNIT}*"')
_STRING_PREFIX = re.compile(
    rf'"{_STRING_UNIT}*(?P<escape>\\(?:u[0-9a-fA-F]{{0,3}})?)?'
)
_REQUEST_NUMBER = re.compile(
    r"(?<![\w.])[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?(?!\w|\.[0-9])"
)
_QUOTED_TEXT = re.compile(
    r"""(?<!\w)(?:"(?P<double>(?:\\.|[^"\\])*)"|"""
    r"""'(?P<single>(?:\\.|[^'\\]|'(?=\w))*)')(?!\w)""",
    re.DOTALL,
)
_WORD = re.compile(r"[\w]+(?:['-][\w]+)*")
_REGEX_PARAMETER = re.compile(r"\b(?:regex|regular expression)\b")
_REGEX_TEMPLATES: dict[str | None, str] = {
    r"\d+": "Match numbers or consecutive digits as a single occurrence.",
    r"\w+": (
        "Match a sequence of word characters including letters, digits or underscores."
    ),
    r"\s+": "Match a run of whitespace characters such as spaces or tabs.",
    r"[A-Za-z]+": "Match a sequence of alphabetic letters regardless of case.",
    r"[A-Z]+": "Match consecutive uppercase or capital letters.",
    r"[a-z]+": "Match consecutive lowercase letters.",
    r"[aeiouAEIOU]": "Match each English vowel, uppercase or lowercase.",
    r"[^\w\s]+": "Match runs of punctuation characters.",
    r"[A-Fa-f0-9]+": "Match hexadecimal digits.",
    r"\n": "Match a line break or newline character.",
    None: "Match a custom regular expression or special pattern described by the user.",
}


def _chat_prompt(system: str, request: str, answer_prefix: str) -> str:
    """Frame a Qwen chat turn and start its non-thinking response."""
    system = system.replace("<|", "< |")
    request = request.replace("<|", "< |")
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        f"{answer_prefix}"
    )


def _number_literals(prompt: str, parameter_type: str) -> set[str]:
    """Collect JSON representations of explicit numbers in the request."""
    values = set()
    for match in _REQUEST_NUMBER.finditer(prompt):
        literal = match.group()
        if parameter_type == "integer" and any(c in literal for c in ".eE"):
            continue
        try:
            number = (
                float(literal) if any(c in literal for c in ".eE") else int(literal)
            )
        except ValueError:
            continue
        if isinstance(number, float) and not math.isfinite(number):
            continue
        values.add(json.dumps(number))
    return values


def _unquote(match: re.Match[str]) -> str:
    """Remove the surrounding quote and unescape its literal occurrence."""
    if match["double"] is not None:
        return match["double"].replace(r'\"', '"')
    return match["single"].replace(r"\'", "'")


def _named_symbol(text: str) -> str | None:
    """Resolve a Unicode character name supplied as a punctuation symbol."""
    name = text.upper()
    for candidate in (name, name.removesuffix("S")):
        try:
            symbol = unicodedata.lookup(candidate)
        except KeyError:
            continue
        if len(symbol) == 1 and not symbol.isalnum():
            return symbol
    return None


def _explicit_strings(prompt: str, name: str) -> set[str]:
    """Ground named fields, source passages, and replacements in explicit spans."""
    name = name.lower().replace("_", " ")
    field = re.escape(name)
    assignment = re.search(
        rf"\b(?:exact\s+{field}\s+|{field}\s+(?:set to|is|to)\s+|"
        rf"{field}\s*:\s*)(?:this exact text:\s*)?(.+)$",
        prompt,
        re.IGNORECASE | re.DOTALL,
    )
    if assignment:
        text = assignment[1].strip()
        quoted = _QUOTED_TEXT.fullmatch(text)
        return {_unquote(quoted) if quoted else text}

    quoted_spans = list(_QUOTED_TEXT.finditer(prompt))
    if re.search(r"\b(?:replacement|substitution)\b", name):
        literals = set()
        for marker in re.finditer(r"\b(?:with|by)\s+", prompt, re.IGNORECASE):
            if any(
                span.start() <= marker.start() < span.end()
                for span in quoted_spans
            ):
                continue
            quoted = _QUOTED_TEXT.match(prompt, marker.end())
            if quoted:
                literals.add(_unquote(quoted))
            else:
                tail = re.split(
                    r"\s+(?:in|inside|within)\s+",
                    prompt[marker.end():],
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip()
                if tail:
                    literals.add(_named_symbol(tail) or tail)
        if literals:
            return literals

    if re.search(r"\b(?:source|input)\b", name):
        passages = {
            _unquote(span)
            for span in quoted_spans
            if re.search(
                r"\b(?:in|from|inside|within)\s*$",
                prompt[:span.start()],
                re.IGNORECASE,
            )
        }
        if passages:
            return passages
    return {_unquote(span) for span in quoted_spans}


def _string_literals(prompt: str, name: str) -> set[str]:
    """Offer copies of request text and symbols explicitly named in it."""
    values = _explicit_strings(prompt, name)
    if values:
        return {json.dumps(value) for value in values}
    words = list(_WORD.finditer(prompt))
    for start, word in enumerate(words):
        for end in words[start:start + 4]:
            text = prompt[word.start():end.end()]
            values.add(text)
            symbol = _named_symbol(text)
            if symbol is not None:
                values.add(symbol)
    return {json.dumps(value) for value in values}


def _match_request(prompt: str) -> str:
    """Isolate the matching instruction from quoted passages and replacements."""
    quoted = list(_QUOTED_TEXT.finditer(prompt))
    for boundary in re.finditer(r"\s+(?:in|with|from|by)\s+", prompt, re.IGNORECASE):
        if not any(span.start() <= boundary.start() < span.end() for span in quoted):
            return prompt[:boundary.start()]
    return prompt


class ConstrainedDecoder:
    """Use model scores to select a tool and generate compatible arguments."""

    @validate_call
    def __init__(
        self,
        model: Any,
        vocab_file_path: Path | str,
        function_definitions: list[FunctionDefinition],
    ) -> None:
        """Store the public SDK instance, vocabulary, and runtime tool catalog."""
        if not function_definitions:
            raise ValueError("At least one function definition is required.")
        self.model = model
        self.vocab_parser = VocabParser(vocab_file_path)
        self.function_definitions = function_definitions
        self._string_masks: dict[tuple[str, str], set[int]] = {}

    def _encode(self, text: str) -> list[int]:
        """Convert text to a flat token list using the SDK."""
        return cast(list[list[int]], self.model.encode(text).tolist())[0]

    def _select_function(self, prompt: str) -> FunctionDefinition:
        """Rank valid tool labels and use request likelihood for close choices."""
        definitions = self.function_definitions
        if len(definitions) == 1:
            return definitions[0]

        if len(definitions) <= len(ascii_uppercase):
            labels = list(zip(ascii_uppercase, definitions))
            options = "\n".join(
                f"{letter}. {fn.name}: {fn.description}" for letter, fn in labels
            )
            system = (
                "Choose the correct function for the user request. "
                f"Reply with one option letter.\n{options}\n"
            )
            context = _chat_prompt(
                system, prompt + "\nWhich option matches this request?", "Answer:"
            )
            logits = self.model.get_logits_from_input_ids(self._encode(context))
            scores = [
                max(logits[self._encode(text)[0]] for text in (label, f" {label}"))
                for label, _ in labels
            ]
            ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            best, runner_up = ranked[:2]
            if scores[best] - scores[runner_up] >= 2.0:
                return definitions[best]

        # A fixed label can attract a high prior score regardless of the request.
        # Re-score semantic fit without any labels when the first pass is close.
        request_ids = self._encode(prompt)
        if not request_ids:
            request_ids = self._encode(" ")

        def request_score(definition: FunctionDefinition) -> float:
            prefix = (
                f"Function: {definition.name}\nDescription: {definition.description}"
                "\nA matching user request for this function:\n"
            )
            return float(
                self.model.score_continuation(self._encode(prefix), request_ids)
            )

        return max(definitions, key=request_score)

    def _get_string_tokens(self, value: str, separator: str) -> set[int]:
        """Allow whole vocabulary tokens that keep a valid JSON string prefix."""
        if _STRING_COMPLETE.fullmatch(value):
            return self.vocab_parser.get_matching_token_ids({separator})

        if value:
            match = _STRING_PREFIX.fullmatch(value)
            if match is None:
                return set()
            escape = match["escape"] or ""
            if escape.startswith("\\u"):
                escape = "\\u" + "0" * (len(escape) - 2)
            representation = '"' + escape
        else:
            representation = ""

        key = (representation, separator)
        if key not in self._string_masks:
            masks = set()
            for token_id, text in self.vocab_parser.printable_ascii_tokens:
                candidate = representation + text
                if (
                    _STRING_PREFIX.fullmatch(candidate)
                    or _STRING_COMPLETE.fullmatch(candidate.removesuffix(separator))
                ):
                    masks.add(token_id)
            self._string_masks[key] = masks
        return self._string_masks[key]

    def _get_value_tokens(
        self, value: str, parameter_type: str, separator: str, literals: set[str]
    ) -> set[int]:
        """Return IDs for type-valid continuations of the active argument."""
        if parameter_type == "boolean":
            literals = {"true", "false"}
        if literals:
            targets = {
                literal + separator
                for literal in literals
                if (literal + separator).startswith(value)
            }
            return self.vocab_parser.get_matching_token_ids(targets, prefix=value)
        if parameter_type == "string":
            return self._get_string_tokens(value, separator)

        if parameter_type == "integer":
            terminal = _JSON_INTEGER
            prefix = rf"{_JSON_INTEGER}|-?"
            alphabet = "-0123456789"
        else:
            terminal, prefix, alphabet = _JSON_NUMBER, _NUMBER_PREFIX, "0123456789-+.eE"
        next_strings = {char for char in alphabet if re.fullmatch(prefix, value + char)}
        if re.fullmatch(terminal, value):
            next_strings.add(separator)
        return self.vocab_parser.get_matching_token_ids(next_strings)

    def _decode_value(
        self,
        input_ids: list[int],
        parameter_type: str,
        separator: str,
        literals: set[str],
        max_tokens: int,
        initial_value: str = "",
    ) -> str:
        """Mask incompatible token scores until one typed value is complete."""
        value = initial_value
        for _ in range(max_tokens):
            allowed = self._get_value_tokens(value, parameter_type, separator, literals)
            if not allowed:
                raise ValueError(f"No valid token for {parameter_type} argument.")
            if len(allowed) == 1:
                token_id = next(iter(allowed))
            else:
                logits = self.model.get_logits_from_input_ids(input_ids)
                token_id = max(allowed, key=lambda index: (logits[index], -index))
            input_ids.append(token_id)
            value += self.vocab_parser.get_token_str(token_id)
            if value.endswith(separator):
                candidate = value[:-1]
                try:
                    json.loads(candidate)
                except json.JSONDecodeError:
                    continue
                return candidate
        raise ValueError(
            f"Token limit reached while generating a {parameter_type} argument."
        )

    def generate(self, prompt: str, max_tokens: int = 128) -> str:
        """Return a complete function-call JSON object or report decoding failure."""
        function = self._select_function(prompt)
        parameters: dict[str, Any] = {}
        types = {key: value.type for key, value in function.parameters.items()}
        system = (
            "Extract the arguments for the specified function from the user request. "
            "Return just the JSON object of arguments. Do not perform the operation. "
            "Use the exact words, spelling and capitalization of input text. "
            "For a named symbol use the symbol itself. If an argument is a regular "
            "expression, supply a regex pattern, with word boundaries for whole "
            "words.\n"
            f"Function: {function.name}. {function.description}\n"
            f"Argument types: {json.dumps(types)}"
        )
        fields: list[str] = []
        for name, param_type in types.items():
            key_prefix = json.dumps(name) + ": "
            if param_type == "string":
                value = self._decode_string_field(prompt, name, function, max_tokens)
            else:
                answer = "{" + ",".join([*fields, key_prefix])
                input_ids = self._encode(_chat_prompt(system, prompt, answer))
                separator = "}" if len(fields) + 1 == len(types) else ","
                literals = _number_literals(prompt, param_type)
                value = self._decode_value(
                    input_ids, param_type, separator, literals, max_tokens
                )
            fields.append(key_prefix + value)
            parameters[name] = json.loads(value)

        return json.dumps(
            {"prompt": prompt, "name": function.name, "parameters": parameters},
            ensure_ascii=True,
            allow_nan=False,
        )

    def _decode_string_field(
        self,
        prompt: str,
        name: str,
        function: FunctionDefinition,
        max_tokens: int,
    ) -> str:
        """Ask for one string value and decode it under the string grammar."""
        if _REGEX_PARAMETER.search(name.lower().replace("_", " ")):
            request = _match_request(prompt)
            if not _QUOTED_TEXT.search(request):
                pattern = self._select_regex_template(request)
                if pattern is not None:
                    return json.dumps(pattern)
            instructions = (
                "Translate the search description into one Python re pattern. "
                "Use ordinary character classes and quantifiers. Output only the "
                "pattern as a JSON string, without slash delimiters.\n"
                'A run of whitespace: "\\\\s+"\n'
                'A comma or semicolon: "[,;]"\n'
                'The whole word apple: "\\\\bapple\\\\b"\n'
                "Use a + quantifier to match a sequence of consecutive characters "
                "from the same class as one occurrence."
            )
            literals: set[str] = set()
        else:
            instructions = (
                "Copy the requested input argument from the user request. "
                "Preserve the exact spelling and capitalization. "
                "If a punctuation symbol is named, give the actual symbol."
            )
            literals = _string_literals(prompt, name)
            request = prompt
        system = (
            f"{instructions}\nFunction: {function.name}. {function.description}\n"
            f"Argument to extract: {name} (string)\n"
            "Give only the value as a JSON string."
        )
        input_ids = self._encode(_chat_prompt(system, request, '"'))
        return self._decode_value(
            input_ids, "string", "}", literals, max_tokens, initial_value='"'
        )

    def _select_regex_template(self, request: str) -> str | None:
        """Let the model rank reusable regex behaviors before free decoding."""
        request_ids = self._encode(request)
        if not request_ids:
            return None
        scores = []
        for pattern, behavior in _REGEX_TEMPLATES.items():
            prefix = f"Regex behavior: {behavior}\nA matching search request:\n"
            score = float(
                self.model.score_continuation(self._encode(prefix), request_ids)
            )
            scores.append((score, pattern))
        scores.sort(key=lambda item: item[0], reverse=True)
        (best_score, best), (second_score, _) = scores[:2]
        return best if best_score - second_score >= 0.4 else None
