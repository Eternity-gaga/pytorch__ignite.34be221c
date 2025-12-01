from typing import Any, Callable, Dict, Optional

from ignite.distributed import utils as idist
from ignite.utils import setup_logger

__all__ = [
    "Parallel",
]


class Parallel:
    def __init__(
        self,
        backend: Optional[str] = None,
        nproc_per_node: Optional[int] = None,
        nnodes: Optional[int] = None,
        node_rank: Optional[int] = None,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
        init_method: Optional[str] = None,
        **spawn_kwargs: Any,
    ) -> None:
        self.backend = backend
        self.nproc_per_node = nproc_per_node
        self.nnodes = nnodes
        self.node_rank = node_rank
        self.master_addr = master_addr
        self.master_port = master_port
        self.init_method = init_method
        self.spawn_kwargs = spawn_kwargs
        self._logger = setup_logger(__name__ + "." + self.__class__.__name__)

    @staticmethod
    def _setup_spawn_params(
        nproc_per_node: int,
        nnodes: Optional[int] = None,
        node_rank: Optional[int] = None,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
        init_method: Optional[str] = None,
        **spawn_kwargs: Any,
    ) -> Dict:
        spawn_params = {}
        if nnodes is not None:
            spawn_params["nnodes"] = nnodes
            if node_rank is None:
                raise ValueError("If nnodes > 1, node_rank must be specified")
            spawn_params["node_rank"] = node_rank
        if master_addr is not None:
            spawn_params["master_addr"] = master_addr
            if master_port is None:
                raise ValueError("If master_addr is specified, master_port must be specified")
            spawn_params["master_port"] = master_port
        if init_method is not None:
            spawn_params["init_method"] = init_method
        spawn_params.update(spawn_kwargs)
        spawn_params["nproc_per_node"] = nproc_per_node
        return spawn_params

    def run(self, func: Callable, *args: Any, **kwargs: Any) -> None:
        if self.nproc_per_node is not None:
            spawn_kwargs = self._setup_spawn_params(
                nproc_per_node=self.nproc_per_node,
                nnodes=self.nnodes,
                node_rank=self.node_rank,
                master_addr=self.master_addr,
                master_port=self.master_port,
                init_method=self.init_method,
                **self.spawn_kwargs,
            )
            idist.spawn(self.backend, func, args=args, kwargs=kwargs, **spawn_kwargs)
        else:
            with idist.Parallel(backend=self.backend) as _:
                func(idist.get_local_rank(), *args, **kwargs)

    def __enter__(self) -> "Parallel":
        if self.backend is not None:
            idist.initialize(self.backend)
        return self

    def __exit__(self, *args: Any, **kwargs: Any) -> None:
        if self.backend is not None:
            idist.finalize()
