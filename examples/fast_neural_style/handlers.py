import sys


class Progbar(object):

    def __init__(self, loader, metrics):
        """Initialize the progress bar with a data loader and metrics to track.
        
        Args:
            loader: Data loader to track progress of
            metrics: List of metric names to track
        """
        self.loader = loader
        self.metrics = metrics
        self.n_batches = len(loader)
        self.running_metrics = {metric: 0.0 for metric in metrics}
        self.count = 0

    def _calc_running_avg(self, engine):
        """Calculate running averages of metrics from the engine's state.
        
        Args:
            engine: Training engine containing metric values
        """
        self.count += 1
        for metric in self.metrics:
            value = engine.state.metrics.get(metric, 0.0)
            self.running_metrics[metric] += (value - self.running_metrics[metric]) / self.count

    def __call__(self, engine):
        """Update and display the progress bar.
        
        Args:
            engine: Training engine containing current iteration info
        """
        self._calc_running_avg(engine)
        current_iter = engine.state.iteration % self.n_batches
        if current_iter == 0:
            current_iter = self.n_batches

        progress = current_iter / self.n_batches
        bar_length = 20
        filled_length = int(bar_length * progress)
        bar = '=' * filled_length + '-' * (bar_length - filled_length)

        metrics_str = ' - '.join(
            f'{metric}: {self.running_metrics[metric]:.4f}' 
            for metric in self.metrics
        )

        sys.stdout.write(
            f'\r[{bar}] {current_iter}/{self.n_batches} '
            f'({progress:.0%}) - {metrics_str}'
        )
        sys.stdout.flush()

        if current_iter == self.n_batches:
            print()
