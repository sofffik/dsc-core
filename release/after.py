"""Run from the source root after installing DSC Core. No downloads required."""
from dsc_core import Scorer, train


def main():
    paragraphs = [
        "The archive keeps one copy of every source file.\n\n",
        "The first trial will open on Tomorrow.\n\n",
        "Participants can leave feedback in the shared log.\n\n",
    ]
    first = "".join(paragraphs).encode()
    revised = first.replace(b"Monday", b"Thursday")
    params = train([first], steps=30, batch_size=32)
    session = Scorer(params)
    session.score(first)
    result = session.score(revised)
    verified = Scorer(params).score(revised, "full")
    assert (result.predictions == verified.predictions).all()
    assert abs(result.losses - verified.losses).max() <= 1e-12
    print(f"Reused {result.reused} predictions and recomputed {result.computed}.")
    print("All predictions match the full pass.")


if __name__ == "__main__":
    main()
