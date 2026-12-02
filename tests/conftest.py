import pytest

from dobermann import GraphSeg, SentenceTransformerEmbedder, TextTiling


# Loading the model takes seconds, so the tests share one real embedder
# and the segmenters built around it. Tests must not modify them.
@pytest.fixture(scope="session")
def embedder():
    return SentenceTransformerEmbedder.default()


@pytest.fixture(scope="session")
def text_tiling(embedder):
    return TextTiling.default(embedder=embedder)


@pytest.fixture(scope="session")
def graph_seg(embedder):
    return GraphSeg.default(embedder=embedder)
