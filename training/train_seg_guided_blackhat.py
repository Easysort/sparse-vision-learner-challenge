"""Train seg from scratch with Guided + blackhat preprocessing."""
if __package__:
    from . import guided_training, train_seg
else:
    import guided_training
    import train_seg


def main():
    guided_training.run(train_seg, "blackhat")


if __name__ == "__main__":
    main()
