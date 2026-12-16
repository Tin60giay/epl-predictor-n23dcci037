"""Rebuild the complete dashboard or refresh predictions from saved inputs."""
import argparse
from .paths import prepare_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "export"])
    args = parser.parse_args()
    prepare_outputs()
    if args.mode == "build":
        from . import v1, v2, v3
        print("V1: recent form")
        print(v1.run()[6].to_string(index=False))
        print("V2: Elo and form")
        v2.main()
        print("V3A and V3B: match statistics and odds")
        v3.main()

    from . import export
    export.main()


if __name__ == "__main__":
    main()
