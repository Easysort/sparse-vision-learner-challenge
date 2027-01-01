"""Train seg from scratch with Guided + lab_usm preprocessing."""
if __package__:
    from . import guided_training, train_seg
else:
    import guided_training
    import train_seg


def main():
    guided_training.run(train_seg, "lab_usm")


if __name__ == "__main__":
    main()
