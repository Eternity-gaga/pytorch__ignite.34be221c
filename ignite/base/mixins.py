from collections import OrderedDict
from collections.abc import Mapping
from typing import Tuple


class Serializable:
    _state_dict_all_req_keys: Tuple = ()
    _state_dict_one_of_opt_keys: Tuple = ()

    def state_dict(self) -> OrderedDict:
        """Returns an OrderedDict containing the object's state"""
        state_dict = OrderedDict()
        for key in self._state_dict_all_req_keys + self._state_dict_one_of_opt_keys:
            if hasattr(self, key):
                state_dict[key] = getattr(self, key)
        return state_dict

    def load_state_dict(self, state_dict: Mapping) -> None:
        """Loads the object's state from a dictionary after validation"""
        # Check all required keys are present
        missing_req_keys = [key for key in self._state_dict_all_req_keys if key not in state_dict]
        if missing_req_keys:
            raise ValueError(f"Missing required keys in state_dict: {missing_req_keys}")
        
        # Check at least one optional key is present (if any optional keys defined)
        if self._state_dict_one_of_opt_keys:
            has_opt_key = any(key in state_dict for key in self._state_dict_one_of_opt_keys)
            if not has_opt_key:
                raise ValueError(
                    f"State dict must contain at least one of: {self._state_dict_one_of_opt_keys}"
                )
        
        # Set attributes from state_dict
        for key, value in state_dict.items():
            setattr(self, key, value)
