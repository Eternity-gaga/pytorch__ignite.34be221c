"""
 MNIST example with training and validation monitoring using Neptune.

 Requirements:
    Neptune: `pip install neptune-client`

 Usage:

    Run the example:
    ```bash
    python mnist_with_neptune_logger.py
    ```

    Go to https://neptune.ai and explore your experiment.

Note:
    You can see an example experiment here:
    https://ui.neptune.ai/o/shared/org/pytorch-ignite-integration/e/PYTOR-26/charts
"""
from argparse import ArgumentParser

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import SGD
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, Normalize, ToTensor

from ignite.contrib.handlers.neptune_logger import (
    global_step_from_engine,
    GradsScalarHandler,
    NeptuneLogger,
    NeptuneSaver,
    WeightsScalarHandler,
)
from ignite.engine import create_supervised_evaluator, create_supervised_trainer, Events
from ignite.handlers import Checkpoint
from ignite.metrics import Accuracy, Loss
from ignite.utils import setup_logger


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=-1)


def get_data_loaders(train_batch_size, val_batch_size):
    data_transform = Compose([ToTensor(), Normalize((0.1307,), (0.3081,))])

    train_loader = DataLoader(
        MNIST(download=True, root=".", transform=data_transform, train=True), batch_size=train_batch_size, shuffle=True
    )

    val_loader = DataLoader(
        MNIST(download=False, root=".", transform=data_transform, train=False), batch_size=val_batch_size, shuffle=False
    )
    return train_loader, val_loader


def run(train_batch_size, val_batch_size, epochs, lr, momentum):
    """TODO: Implement this function"""
    # Set up data loaders
    train_loader, val_loader = get_data_loaders(train_batch_size, val_batch_size)
    
    # Initialize model, optimizer, and loss function
    model = Net()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    optimizer = SGD(model.parameters(), lr=lr, momentum=momentum)
    criterion = nn.NLLLoss()
    
    # Create Ignite engines
    trainer = create_supervised_trainer(model, optimizer, criterion, device=device)
    trainer.logger = setup_logger("Trainer")
    
    metrics = {
        'accuracy': Accuracy(),
        'loss': Loss(criterion)
    }
    evaluator = create_supervised_evaluator(model, metrics=metrics, device=device)
    evaluator.logger = setup_logger("Evaluator")
    
    # Set up Neptune logging
    npt_logger = NeptuneLogger(
        api_token=None,  # Set your API token here or via NEPTUNE_API_TOKEN environment variable
        project_name="shared/pytorch-ignite-integration",  # Change to your project
        name="ignite-mnist-example",
        tags=["pytorch-ignite", "mnist"],
    )
    
    # Log gradients and weights
    npt_logger.attach(
        trainer,
        log_handler=GradsScalarHandler(model, tag="training/grads"),
        event_name=Events.ITERATION_COMPLETED
    )
    
    npt_logger.attach(
        trainer,
        log_handler=WeightsScalarHandler(model, tag="training/weights"),
        event_name=Events.ITERATION_COMPLETED
    )
    
    # Log training loss
    @trainer.on(Events.ITERATION_COMPLETED)
    def log_training_loss(engine):
        npt_logger.log_metric("training/loss", engine.state.output)
    
    # Log validation metrics after each epoch
    @trainer.on(Events.EPOCH_COMPLETED)
    def log_validation_results(engine):
        evaluator.run(val_loader)
        metrics = evaluator.state.metrics
        npt_logger.log_metric("validation/avg_loss", metrics['loss'])
        npt_logger.log_metric("validation/avg_accuracy", metrics['accuracy'])
    
    # Add checkpoint handler
    checkpoint_handler = Checkpoint(
        {'model': model, 'optimizer': optimizer},
        NeptuneSaver(npt_logger),
        n_saved=1,
        score_function=lambda engine: engine.state.metrics['accuracy'],
        score_name="val_accuracy",
        filename_prefix="best",
        global_step_transform=global_step_from_engine(trainer),
    )
    evaluator.add_event_handler(Events.COMPLETED, checkpoint_handler, {'model': model})
    
    # Run the training
    trainer.run(train_loader, max_epochs=epochs)
    
    # Close the logger
    npt_logger.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64, help="input batch size for training (default: 64)")
    parser.add_argument(
        "--val_batch_size", type=int, default=1000, help="input batch size for validation (default: 1000)"
    )
    parser.add_argument("--epochs", type=int, default=10, help="number of epochs to train (default: 10)")
    parser.add_argument("--lr", type=float, default=0.01, help="learning rate (default: 0.01)")
    parser.add_argument("--momentum", type=float, default=0.5, help="SGD momentum (default: 0.5)")

    args = parser.parse_args()

    run(args.batch_size, args.val_batch_size, args.epochs, args.lr, args.momentum)
