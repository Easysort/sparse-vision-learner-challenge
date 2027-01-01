"""Train bbox from scratch with Guided + lab_usm preprocessing."""
if __package__:
    from . import guided_training, train_bbox
else:
    import guided_training
    import train_bbox


def main():
    guided_training.run(train_bbox, "lab_usm")


if __name__ == "__main__":
    main()
