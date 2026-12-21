import json
import argparse
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 15,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 15,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    }
)


def main(args: argparse.Namespace):
    model_name = args.model_name
    with open(f"histories/training_history_{model_name}.json", "r") as read_content:
        history = json.load(read_content)
    plt.figure(figsize=(10, 4.2))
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

    plt.subplots_adjust(wspace=0.35)
    plt.savefig(f"histories/train_history_{model_name}.pdf")

    # plt.figure()
    # plt.subplot(1, 3, 1)
    # plt.plot(
    #     history["epoch"],
    #     history["train_h1_u_loss"],
    #     label="Training H1-Loss for u",
    #     color="blue",
    # )
    # plt.plot(
    #     history["epoch"],
    #     history["val_h1_u_loss"],
    #     label="Validation H1-Loss for u",
    #     color="red",
    # )
    # plt.yscale("log")
    # plt.title("Training vs Validation H1-Loss for u")
    # plt.xlabel("Epoch")
    # plt.ylabel("Loss")

    # plt.subplot(1, 3, 2)
    # plt.plot(
    #     history["epoch"],
    #     history["train_h1_v_loss"],
    #     label="Training H1-Loss for v",
    #     color="blue",
    # )
    # plt.plot(
    #     history["epoch"],
    #     history["val_h1_v_loss"],
    #     label="Validation H1-Loss for v",
    #     color="red",
    # )
    # plt.yscale("log")
    # plt.title("Training vs Validation H1-Loss for v")
    # plt.xlabel("Epoch")
    # plt.ylabel("Loss")

    # plt.subplot(1, 3, 3)
    # plt.plot(
    #     history["epoch"],
    #     history["train_h1_p_loss"],
    #     label="Training H1-Loss for p",
    #     color="blue",
    # )
    # plt.plot(
    #     history["epoch"],
    #     history["val_h1_p_loss"],
    #     label="Validation H1-Loss for p",
    #     color="red",
    # )
    # plt.yscale("log")
    # plt.title("Training vs Validation H1-Loss for p")
    # plt.xlabel("Epoch")
    # plt.ylabel("Loss")
    # plt.legend()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training losses.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="UNet3_E4.1a",
    )

    main(parser.parse_args())
