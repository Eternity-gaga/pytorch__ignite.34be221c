from abc import ABCMeta, abstractmethod
from numbers import Number
from typing import Any, Callable, cast, List, Optional, Union

import torch


class ComputationModel(metaclass=ABCMeta):
    """Base class for distributed computation models and defines interface methods.
    This class is public and should be used for other custom derived distributed models.
    """
    _ext_local_rank: Optional[int] = None

    def __init__(self) ->None:
        """Initialize the computation model"""
        self._setup_attrs()

    def _setup_attrs(self) ->None:
        """Setup any required attributes for the model"""
        pass

    @abstractmethod
    def _compute_nproc_per_node(self) ->int:
        """Compute number of processes per node"""
        pass

    @abstractmethod
    def get_local_rank(self) ->int:
        """Get local rank of current process"""
        pass

    @abstractmethod
    def get_rank(self) ->int:
        """Get global rank of current process"""
        pass

    @abstractmethod
    def get_world_size(self) ->int:
        """Get total number of processes"""
        pass

    @abstractmethod
    def get_nproc_per_node(self) ->int:
        """Get number of processes per node"""
        pass

    @abstractmethod
    def get_nnodes(self) ->int:
        """Get total number of nodes"""
        pass

    @abstractmethod
    def get_node_rank(self) ->int:
        """Get rank of current node"""
        pass

    @abstractmethod
    def device(self) ->torch.device:
        """Get the device to use for computations"""
        pass

    @abstractmethod
    def backend(self) ->Optional[str]:
        """Get the backend being used"""
        pass

    @abstractmethod
    def finalize(self) ->None:
        """Clean up any resources"""
        pass

    @staticmethod
    @abstractmethod
    def create_from_context() ->Optional['ComputationModel']:
        """Create model from current context"""
        pass

    @staticmethod
    @abstractmethod
    def create_from_backend(backend: str, **kwargs: Any) ->'ComputationModel':
        """Create model from specified backend"""
        pass

    @staticmethod
    @abstractmethod
    def spawn(*args: Any, **kwargs: Any) ->None:
        """Spawn processes for distributed computation"""
        pass

    _collective_op_dtype: Any = None

    @staticmethod
    def _encode_str(x: str, device: torch.device, size: int) ->torch.Tensor:
        """Encode string as tensor for distributed operations"""
        pass

    def _get_max_length(self, x: str, device: torch.device) ->int:
        """Get maximum length needed to encode string"""
        pass

    @staticmethod
    def _encode_input_data(x: Union[torch.Tensor, float, str, None], is_src: bool) ->List[int]:
        """Encode input data for transmission"""
        pass

    @staticmethod
    def _decode_as_placeholder(encoded_msg: List[int], device: torch.device) ->Union[torch.Tensor, float, str]:
        """Decode received data into appropriate type"""
        pass

    def _setup_placeholder(self, x: Union[torch.Tensor, float, str, None], device: torch.device, is_src: bool) ->Union[torch.Tensor, float, str]:
        """Setup placeholder for data transmission"""
        pass

    @staticmethod
    def _decode_str(xs: torch.Tensor) ->List[str]:
        """Decode tensor back to string"""
        pass

    def _apply_op(self, tensor: torch.Tensor, device: torch.device, fn: Callable, *args: Any, **kwargs: Any) ->torch.Tensor:
        """Apply operation to tensor"""
        pass

    def _collective_op(self, tensor: Union[torch.Tensor, float, str], fn: Callable, *args: Any, **kwargs: Any) ->Union[torch.Tensor, float, List[float], List[str]]:
        """Perform collective operation"""
        pass

    def all_reduce(self, tensor: Union[torch.Tensor, float], op: str='sum', group: Optional[Any]=None) ->Union[torch.Tensor, float]:
        """Perform all-reduce operation"""
        pass

    def all_gather(self, tensor: Union[torch.Tensor, float, str], group: Optional[Any]=None) ->Union[torch.Tensor, float, List[float], List[str]]:
        """Perform all-gather operation"""
        pass

    def new_group(self, ranks: List[int], **kwargs: Any) ->Any:
        """Create new process group"""
        pass

    def broadcast(self, tensor: Union[torch.Tensor, float, str, None], src: int=0, safe_mode: bool=False) ->Union[torch.Tensor, float, str]:
        """Broadcast tensor from source to all processes"""
        pass

    @abstractmethod
    def _do_all_reduce(self, tensor: torch.Tensor, op: str='SUM', group: Optional[Any]=None) ->torch.Tensor:
        """Implementation of all-reduce operation"""
        pass

    @abstractmethod
    def _do_all_gather(self, tensor: torch.Tensor, group: Optional[Any]=None) ->torch.Tensor:
        """Implementation of all-gather operation"""
        pass

    @abstractmethod
    def _do_broadcast(self, tensor: torch.Tensor, src: int) ->torch.Tensor:
        """Implementation of broadcast operation"""
        pass

    @abstractmethod
    def barrier(self) ->None:
        """Synchronize all processes"""
        pass

    @abstractmethod
    def _do_new_group(self, ranks: List[int], **kwargs: Any) ->Any:
        """Implementation of new group creation"""
        pass


class _SerialModel(ComputationModel):
    """Private class defines non-distributed computation model for code compatibility with other distributed models."""

    name = "serial"
    available_backends = ()

    def __init__(self, _backend: Optional[str] = None, **kwargs: Any) -> None:
        super(_SerialModel, self).__init__()

    def get_local_rank(self) -> int:
        return 0

    def get_rank(self) -> int:
        return 0

    def get_world_size(self) -> int:
        return 1

    def get_nproc_per_node(self) -> int:
        return 1

    def get_nnodes(self) -> int:
        return 1

    def get_node_rank(self) -> int:
        return 0

    def device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def backend(self) -> Optional[str]:
        return None

    def finalize(self) -> None:
        pass

    def _compute_nproc_per_node(self) -> int:
        return 1

    @staticmethod
    def create_from_context() -> "_SerialModel":
        return _SerialModel()

    @staticmethod
    def create_from_backend(backend: Optional[str] = None, **kwargs: Any) -> "_SerialModel":
        return _SerialModel()

    @staticmethod
    def spawn(*args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Serial computation model does not implement spawn method")

    def all_reduce(
        self, tensor: Union[torch.Tensor, float], op: str = "SUM", group: Optional[Any] = None
    ) -> Union[torch.Tensor, float]:
        return tensor

    def all_gather(
        self, tensor: Union[torch.Tensor, float, str], group: Optional[Any] = None
    ) -> Union[torch.Tensor, float, List[float], List[str]]:
        if isinstance(tensor, torch.Tensor):
            return tensor
        return cast(Union[List[float], List[str]], [tensor])

    def broadcast(
        self, tensor: Union[torch.Tensor, float, str, None], src: int = 0, safe_mode: bool = False
    ) -> Union[torch.Tensor, float, str]:
        if tensor is None:
            raise ValueError("Argument tensor should not be None")
        return tensor

    def _do_all_reduce(self, tensor: torch.Tensor, op: str = "SUM", group: Optional[Any] = None) -> torch.Tensor:
        return tensor

    def _do_all_gather(self, tensor: torch.Tensor, group: Optional[Any] = None) -> torch.Tensor:
        return tensor

    def _do_new_group(self, ranks: List[int], **kwargs: Any) -> Any:
        return ranks

    def _do_broadcast(self, tensor: torch.Tensor, src: int) -> torch.Tensor:
        return tensor

    def barrier(self) -> None:
        pass

    def new_group(self, ranks: List[int], **kwargs: Any) -> Any:
        if isinstance(ranks, list) and all(isinstance(item, int) for item in ranks):
            return self._do_new_group(ranks, **kwargs)
        else:
            raise ValueError("Argument ranks should be list of int")
