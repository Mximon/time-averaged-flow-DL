import json

import matplotlib.pyplot as plt

with open("training_history_FNO_D1a.json", "r") as read_content:
    history = json.load(read_content)


plt.figure()
plt.subplot(1, 2, 1)
plt.plot(
    history["epoch"],
    history["train_h1_loss"],
    label="Training H1-Loss",
    color="blue",
)
plt.plot(
    history["epoch"],
    history["val_h1_loss"],
    label="Validation H1-Loss",
    color="red",
)

plt.title("Training vs Validation H1-Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(
    history["epoch"],
    history["train_h1_loss"],
    label="Training H1-Loss",
    color="blue",
)
plt.plot(
    history["epoch"],
    history["val_h1_loss"],
    label="Validation H1-Loss",
    color="red",
)

plt.yscale("log")
plt.title("Training vs Validation H1-Loss - Log scale")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()


plt.figure()
plt.subplot(1, 3, 1)
plt.plot(
    history["epoch"],
    history["train_h1_u_loss"],
    label="Training H1-Loss for u",
    color="blue",
)
plt.plot(
    history["epoch"],
    history["val_h1_u_loss"],
    label="Validation H1-Loss for u",
    color="red",
)
plt.yscale("log")
plt.title("Training vs Validation H1-Loss for u")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 3, 2)
plt.plot(
    history["epoch"],
    history["train_h1_v_loss"],
    label="Training H1-Loss for v",
    color="blue",
)
plt.plot(
    history["epoch"],
    history["val_h1_v_loss"],
    label="Validation H1-Loss for v",
    color="red",
)
plt.yscale("log")
plt.title("Training vs Validation H1-Loss for v")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 3, 3)
plt.plot(
    history["epoch"],
    history["train_h1_p_loss"],
    label="Training H1-Loss for p",
    color="blue",
)
plt.plot(
    history["epoch"],
    history["val_h1_p_loss"],
    label="Validation H1-Loss for p",
    color="red",
)
plt.yscale("log")
plt.title("Training vs Validation H1-Loss for p")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.show()
