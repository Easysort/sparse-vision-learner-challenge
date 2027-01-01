"""Train bbox from scratch with Guided + blackhat preprocessing."""
if __package__:
    from . import guided_training, train_bbox
else:
    import guided_training
    import train_bbox


def main():
    guided_training.run(train_bbox, "blackhat")


if __name__ == "__main__":
    main()
