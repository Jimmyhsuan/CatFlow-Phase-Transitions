import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from catflow_function import sample_from_conditional_path, timestep_scheduler
from pathlib import Path

class train_dirichlet_flow_matching:
    """Train an Ising flow model on paired spin and temperature batches and save checkpoints.

    The trainer consumes batches of simplex-valued spin configurations and
    scalar thermodynamic conditions, samples intermediate CatFlow states, and
    optimizes the model to predict the target spin distribution.

    Args:
        model: Neural network mapping ``(x_t, t, condition)`` to logits.
        dataloader: PyTorch DataLoader yielding ``(batch_simplex,
            batch_conditional)``.
        optimizer: Optimizer used to update model parameters.
        scheduler: Learning-rate scheduler stepped once per epoch.
        criterion: Loss function comparing model logits with target simplex
            tensors.
        num_epochs (int): Total number of training epochs.
        device: Computation device.
        model_path (str): Explicit checkpoint path from checkpoint_filename().
        training_metadata (dict, optional): Training data and model configuration.
        gradient_accumulation_steps (int): Number of mini-batches accumulated
            before an optimizer update.

    Attributes:
        loss_list (list[float]): Mean training loss recorded for each epoch.
        lr_list (list[float]): Learning rate recorded after each epoch.
    """
    def __init__(self,
                 model=None,
                 dataloader=None,
                 optimizer=None,
                 scheduler=None,
                 criterion=None,
                 num_epochs=None,
                 device=None,
                 model_path=None,
                 gradient_accumulation_steps=1,
                 re_training=False,
                 training_metadata=None
                 ):

        """Configure the model, data loader, optimization schedule and checkpoint settings for
        training.
        """
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.num_epochs = num_epochs
        self.device = device
        self.gradient_accumulation_steps = gradient_accumulation_steps

        self.loss_list = []
        self.lr_list = []

        self.re_training = re_training

        if model_path is None:
            raise ValueError("model_path is required; use checkpoint_filename() to name the checkpoint")
        self.model_path = str(model_path)
        self.training_metadata = training_metadata


    def train(self):
        """Train on the configured batches, update histories, save checkpoints and plot
        learning curves.
        """
        start_epoch = self.load_model()

        self.model.to(self.device)
        self.model.train()

        print(f"Training for {self.num_epochs} epochs...")
        print(f"Gradient accumulation steps: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.dataloader.batch_size * self.gradient_accumulation_steps}")

        for epoch in range(start_epoch, self.num_epochs):
            running_loss = 0.0
            data_iterator = tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
            
            self.optimizer.zero_grad()

            for i, (batch_simplex, batch_conditional) in enumerate(data_iterator):
                torch.compiler.cudagraph_mark_step_begin()

                batch_simplex = batch_simplex.to(self.device)
                batch_conditional = batch_conditional.to(self.device)

                xt, t = sample_from_conditional_path(batch_simplex)
                xt_input = xt.permute(0, 3, 1, 2)

                model_output = self.model.forward(
                    xt_input,
                    t,
                    conditions=[batch_conditional.view(-1)]
                )

                target_labels = batch_simplex.permute(0, 3, 1, 2)
                loss = self.criterion(model_output, target_labels)

                # Normalize each contribution by the accumulation window.
                loss = loss / self.gradient_accumulation_steps
                
                loss.backward()

                if (i + 1) % self.gradient_accumulation_steps == 0 or (i + 1) == len(self.dataloader):
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    

                # Report the loss before gradient accumulation scaling.
                running_loss += loss.item() * self.gradient_accumulation_steps

                data_iterator.set_postfix(loss=running_loss / (i + 1))

            epoch_loss = running_loss / len(self.dataloader)
            self.loss_list.append(epoch_loss)

            self.scheduler.step()

            current_lr_at_epoch_end = self.optimizer.param_groups[0]['lr']
            self.lr_list.append(current_lr_at_epoch_end)

            print(f"Epoch [{epoch+1}/{self.num_epochs}] finished, Average Loss: {epoch_loss:.4f},"
                  f" lr:{current_lr_at_epoch_end:.8f}")

            self.save_model(epoch=epoch)

            if (epoch + 1) % 5 == 0:
                pass

        print("Training complete.")
        self.plot_loss()
        self.plot_lr()

    def plot_loss(self):
        """Plot the recorded training loss by epoch."""
        epochs = list(range(1, len(self.loss_list) + 1))
        plt.figure()
        plt.plot(epochs, self.loss_list, marker='o', linestyle='-')
        plt.xlabel("Epoch")
        plt.ylabel("Average Loss")
        plt.title("Training Loss over Epochs")
        plt.xticks(epochs)
        plt.grid(True)
        plt.show()

    def plot_lr(self):
        """Plot the recorded learning rate by epoch."""
        epochs = list(range(1, len(self.lr_list) + 1))
        plt.figure()
        plt.plot(epochs, self.lr_list, marker='o', linestyle='-')
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.title("Learning Rate Schedule over Epochs")
        plt.xticks(epochs)
        plt.grid(True)
        plt.show()

    def save_model(self, epoch=None):
        """Save the model and available training state with the optional epoch number."""
        path = Path(self.model_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        model_to_save = getattr(self.model, "_orig_mod", self.model)

        checkpoint = {
            "model_state_dict": model_to_save.state_dict(),
            "loss_list": self.loss_list,
            "lr_list": self.lr_list,
        }

        if self.training_metadata is not None:
            checkpoint["training_metadata"] = self.training_metadata

        if epoch is not None:
            checkpoint["epoch"] = epoch

        if self.optimizer is not None:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, path)

    def load_model(self):
        """Restore the available training state and return the starting epoch, or zero for a
        fresh run.
        """
        path = Path(self.model_path)

        if not path.exists():
            print(f"Checkpoint '{path}' not found. Starting training from scratch.")
            return 0

        if self.re_training:
            print(f"Retraining enabled. Ignoring checkpoint '{path}' and starting from scratch.")
            return 0

        checkpoint = torch.load(path, map_location=self.device)
        model_to_load = getattr(self.model, "_orig_mod", self.model)

        if "model_state_dict" in checkpoint:
            model_to_load.load_state_dict(checkpoint["model_state_dict"])

            if self.optimizer is not None and "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            self.loss_list = checkpoint.get("loss_list", [])
            self.lr_list = checkpoint.get("lr_list", [])

            start_epoch = checkpoint.get("epoch", -1) + 1
        else:
            # Older checkpoints store only the state dictionary.
            model_to_load.load_state_dict(checkpoint)
            start_epoch = 0

        print(f"Loaded checkpoint '{path}'")
        return start_epoch
