"""Forward the legacy pipeline command to the Core application."""


def main():
    """Forward the legacy command to the Core application."""
    from alphacore_cli.improvement.pipeline import main

    return main()


if __name__ == "__main__":
    main()
