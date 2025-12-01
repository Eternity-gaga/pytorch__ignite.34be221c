import warnings
from typing import Any, Callable, cast, List, Tuple, Union

import torch

import ignite.distributed as idist
from ignite.exceptions import NotComputableError
from ignite.metrics.metric import Metric, reinit__is_reduced

__all__ = ["EpochMetric"]


class EpochMetric(Metric):
    """Class for metrics that should be computed on the entire output history of a model.
    Model's output and targets are restricted to be of shape ``(batch_size, n_targets)``. Output
    datatype should be `float32`. Target datatype should be `long` for classification and `float` for regression.

    .. warning::

        Current implementation stores all input data (output and target) in as tensors before computing a metric.
        This can potentially lead to a memory error if the input data is larger than available RAM.

        In distributed configuration, all stored data (output and target) is mutually collected across all processes
        using all gather collective operation. This can potentially lead to a memory error.
        Compute method executes ``compute_fn`` on zero rank process only and final result is broadcasted to
        all processes.

    - ``update`` must receive output of the form ``(y_pred, y)``.

    Args:
        compute_fn: a callable with the signature (`torch.tensor`, `torch.tensor`) takes as the input
            `predictions` and `targets` and returns a scalar. Input tensors will be on specified ``device``
            (see arg below).
        output_transform: a callable that is used to transform the
            :class:`~ignite.engine.engine.Engine`'s ``process_function``'s output into the
            form expected by the metric. This can be useful if, for example, you have a multi-output model and
            you want to compute the metric with respect to one of the outputs.
        check_compute_fn: if True, ``compute_fn`` is run on the first batch of data to ensure there are no
            issues. If issues exist, user is warned that there might be an issue with the ``compute_fn``.
            Default, True.
        device: optional device specification for internal storage.

    Example:

        For more information on how metric works with :class:`~ignite.engine.engine.Engine`, visit :ref:`attach-engine`.

        .. include:: defaults.rst
            :start-after: :orphan:

        .. testcode::

            def mse_fn(y_preds, y_targets):
                return torch.mean(((y_preds - y_targets.type_as(y_preds)) ** 2)).item()

            metric = EpochMetric(mse_fn)
            metric.attach(default_evaluator, "mse")
            y_true = torch.tensor([0, 1, 2, 3, 4, 5])
            y_pred = y_true * 0.75
            state = default_evaluator.run([[y_pred, y_true]])
            print(state.metrics["mse"])

        .. testoutput::

            0.5729...

    Warnings:
        EpochMetricWarning: User is warned that there are issues with ``compute_fn`` on a batch of data processed.
        To disable the warning, set ``check_compute_fn=False``.
    """

    def __init__(
        self,
        compute_fn: Callable,
        output_transform: Callable = lambda x: x,
        check_compute_fn: bool = True,
        device: Union[str, torch.device] = torch.device("cpu"),
    ) -> None:
        super(EpochMetric, self).__init__(output_transform=output_transform, device=device)
        self._compute_fn = compute_fn
        self._check_compute_fn = check_compute_fn
        self._predictions = []  # type: List[torch.Tensor]
        self._targets = []  # type: List[torch.Tensor]
        self._first_output = None  # type: Optional[Tuple[torch.Tensor, torch.Tensor]]

    @reinit__is_reduced
    def reset(self) -> None:
        self._predictions = []
        self._targets = []
        self._first_output = None

    def _check_shape(self, output: Tuple[torch.Tensor, torch.Tensor]) -> None:
        y_pred, y = output
        if y_pred.ndimension() != 2:
            raise ValueError(f"Predictions should be of shape (batch_size, n_targets), got {y_pred.shape}")
        if y.ndimension() != 2:
            raise ValueError(f"Targets should be of shape (batch_size, n_targets), got {y.shape}")
        if y.shape != y_pred.shape:
            raise ValueError(f"Predictions and targets should have the same shape, got {y_pred.shape} and {y.shape}")

    def _check_type(self, output: Tuple[torch.Tensor, torch.Tensor]) -> None:
        y_pred, y = output
        if y_pred.dtype != torch.float32:
            warnings.warn(
                f"Predictions should be of dtype float32, got {y_pred.dtype}. "
                "This may lead to unexpected behavior or errors.",
                EpochMetricWarning,
            )
        if y.dtype not in (torch.long, torch.float32, torch.float64):
            warnings.warn(
                f"Targets should be of dtype long (for classification) or float (for regression), got {y.dtype}. "
                "This may lead to unexpected behavior or errors.",
                EpochMetricWarning,
            )

    @reinit__is_reduced
    def update(self, output: Tuple[torch.Tensor, torch.Tensor]) -> None:
        output = (output[0].detach(), output[1].detach())
        if self._first_output is None:
            self._first_output = output
            if self._check_compute_fn:
                try:
                    self._compute_fn(*output)
                except Exception as e:
                    warnings.warn(
                        f"Probably, there is an issue with `compute_fn`:\n {e}",
                        EpochMetricWarning,
                    )

        self._check_shape(output)
        self._check_type(output)

        y_pred, y = output
        self._predictions.append(y_pred.to(self._device))
        self._targets.append(y.to(self._device))

    def compute(self) -> Any:
        if len(self._predictions) == 0 or len(self._targets) == 0:
            raise NotComputableError("EpochMetric must have at least one example before it can be computed.")

        # Gather all predictions and targets across all processes
        predictions = idist.all_gather(torch.cat(self._predictions, dim=0))
        targets = idist.all_gather(torch.cat(self._targets, dim=0))

        # Run compute_fn on zero rank process only
        if idist.get_rank() == 0:
            result = self._compute_fn(predictions, targets)
        else:
            result = None

        # Broadcast result to all processes
        if idist.get_world_size() > 1:
            result = idist.broadcast(result, src=0)

        return result


class EpochMetricWarning(UserWarning):
    pass
