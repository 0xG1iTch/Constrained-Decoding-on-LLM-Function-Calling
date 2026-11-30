from pathlib import Path
from typing import Any, Union
from .vocab_parser import VocabParser
from .models import FunctionDefinition

class ConstrainedDecoder:
    """Enforces JSON schema constraints on LLM decoding using logit masking."""
    def __init__(self, model: Any, vocab_file_path: Path, function_definitions: list[FunctionDefinition],) -> None:
        """Initialize ConstrainedDecoder with model, vocabulary, and function schemas."""
        self.model = model
        self.vocab_parser = VocabParser(vocab_file_path)
        self.function_definitions = function_definitions
        self.func_map = {fn.name: fn for fn in function_definitions}


    def _apply_mask(self, logits: list[float], allowed_token_ids: set[int]) -> list[float]:
        """Apply logit masking by setting non-allowed token scores to -inf.
        Args:
            logits: Raw unconstrained logit scores from the LLM.
            allowed_token_ids: Set of token IDs permitted by current JSON state.
        Returns: The masked logits list where disallowed tokens are -inf. """
        if not allowed_token_ids:
            raise ValueError("No allowed token IDs provided for logit masking.")
        for i in range(len(logits)):
            if i not in allowed_token_ids:
                logits[i] = float('-inf')
        return logits

    def _get_allowed_param_strings( self, params_text: str, func_def: FunctionDefinition) -> set[str]:
        """Determine allowed parameter keys, typed values, or punctuation."""

        written_keys = [key for key in func_def.parameters if f'"{key}":' in params_text]
        remaining_keys = [key for key in func_def.parameters if key not in written_keys]
        for key, param_info in func_def.parameters.items():
            key_marker = f'"{key}":'
            if key_marker in params_text:
                val_text = params_text.split(key_marker)[-1]
                if not (val_text.endswith(", ") or val_text.endswith("}")):
                    param_type = getattr(param_info, "type", param_info)
                    type_str = str(param_type).lower()
                    if "boolean" in type_str:
                        if val_text.strip() == "":
                            return {"true", "false"}
                    elif "number" in type_str:
                        digits = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "-", "."}
                        return digits | ({", "} if remaining_keys else {"}"})
                    elif "string" in type_str:
                        if val_text.strip() == "":
                            return {'"'}
                        elif val_text.startswith(' "') or val_text.startswith('"'):
                            return {'"'}

        if not params_text.strip() or params_text.endswith(", "):
            if remaining_keys:
                return {f'"{k}": ' for k in remaining_keys}
            return {"}"}

        if remaining_keys:
            return {", ", "}"}
        return {"}"}


    def _get_allowed_token_ids(self, current_text: str) -> set[int]:
        """Determine allowed next token IDs based on the current JSON text state.
        Args:
            current_text: The complete generated text up to the current step.
        Returns:
            Set of permitted token IDs for the next step. """

        name_marker = '"name": "fn_'
        param_marker = '", "parameters": {'
        
        # Marker for function name section
        if name_marker in current_text and param_marker not in current_text:
            name_so_far = "fn_" + current_text.split(name_marker)[-1]
            # Case A: full function name and matches a function
            if name_so_far in self.func_map:
                # Force transition to the params block: ', "parameters": {'
                return self.vocab_parser.get_matching_token_ids({param_marker})

            active_candidates = { fn.name for fn in self.function_definitions if fn.name.startswith(name_so_far) }
            if active_candidates:
                return self.vocab_parser.get_matching_token_ids( active_candidates, prefix=name_so_far )

        # Parameters & Args Generation
        if param_marker in current_text:
            selected_func_name = ( current_text.split(name_marker)[-1].split(param_marker)[0] )
            func_def = self.func_map.get(selected_func_name)
            if func_def:
                # Extract text inside "parameters"
                params_text = current_text.split(param_marker)[-1]
                # Determine allowed tokens for argument keys/values or closing '}}'
                allowed_strings = self._get_allowed_param_strings( params_text, func_def )
                if allowed_strings:
                    return self.vocab_parser.get_matching_token_ids(allowed_strings)
        return self.vocab_parser.get_matching_token_ids({"}}"})    



    def generate(self, prompt: str, max_tokens: int = 128) -> str:
        """Generate a schema-compliant JSON function call for a given prompt."""

        current_text = f'{{"prompt": "{prompt}", "name": "fn_'
        input_ids: list[int] = self.model.encode(current_text).tolist()[0]
        for _ in range(max_tokens):
            logits = self.model.get_logits_from_input_ids(input_ids)
            prev_token="fn_"
            allowed_ids = self._get_allowed_token_ids(current_text)
            masked_logits = self._apply_mask(logits=logits, allowed_token_ids=allowed_ids)

            #gredy selection
            next_token_id = max(range(len(masked_logits)), key=lambda i: masked_logits[i])
            # 6. Decode token and append to text
            next_token_str = sel`f.vocab_parser.get_token_str(next_token_id)
            current_text += next_token_str
            if current_text.endswith("}}"):
                break
        return current_text
