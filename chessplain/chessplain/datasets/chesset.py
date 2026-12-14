import pickle
from pathlib import Path

from mlalib.utils import download_from_url

from .chess_dataset import ChessDataset


class Chesset(ChessDataset):
    """
    The Chesset dataset.

    Args:
        id (int): The ID of the training file to (down)load.
        val (bool): Whether to (down)load the validation set. Defaults to False.
        root (str, Path or None): Optional directory to download the dataset to.
        Defaults to the current working directory.
    """

    BASE_URL = "https://huggingface.co/datasets/MLArtiste/chesset/resolve/main"

    def __init__(
        self,
        *,
        id: int | None = None,
        val: bool = False,
        root: str | Path | None = None,
    ):
        root = Path(root) / "chesset"
        if val:
            if id is not None:
                raise ValueError("cannot specify id if val is True")

            filename = "val_set"
            count = 1_000_000

        else:
            if id is None:
                raise ValueError("must specify id if val is False")

            if not isinstance(id, int):
                raise ValueError("id must be an integer")

            elif not 0 <= id <= 315:
                raise ValueError("id must be between 0 and 315")

            metadata = pickle.loads(
                download_from_url(f"{self.BASE_URL}/counts.pkl", root=root).read_bytes()
            )

            filename = f"{id:03d}"
            count = metadata[id]

        url = f"{self.BASE_URL}/{filename}.tfen.zstd"
        self.path = download_from_url(url, root=root)

        super().__init__(paths=self.path, counts=count)
