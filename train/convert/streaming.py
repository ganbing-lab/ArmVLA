"""Batched video reader for full validation with LeRobot 0.7.1."""
from collections import deque
from itertools import groupby

from lerobot.datasets.dataset_reader import DatasetReader


class BatchVideoReader(DatasetReader):
    """Group only the video requests in one sequential LeRobot DataLoader batch.

    The pinned reader already batches tabular lookups, but normally opens and seeks
    each MP4 per sample. Use its multi-timestamp path within each episode instead.
    """
    def get_items(self, indices):
        column = self.hf_dataset.data.column("episode_index")
        self.episodes_in_batch = [column[i].as_py() for i in indices]
        self.pending = deque()
        try:
            return super().get_items(indices)
        finally:
            self.pending.clear()

    def _get_query_timestamps(self, current_ts, query_indices_per_item):
        queries = super()._get_query_timestamps(current_ts, query_indices_per_item)
        pairs = zip(self.episodes_in_batch, queries, strict=True)
        for episode, group in groupby(pairs, key=lambda pair: pair[0]):
            items = [q for _, q in group]
            if len(items) == 1:
                self.pending.append((episode, items[0], super()._query_videos(items[0], episode)))
                continue
            # Validation requests exactly one RGB frame per camera per sample.
            combined = {key: [q[key][0] for q in items] for key in items[0]}
            frames = super()._query_videos(combined, episode)
            for i, query in enumerate(items):
                self.pending.append((episode, query, {key: value[i] for key, value in frames.items()}))
        return queries

    def _query_videos(self, query_timestamps, ep_idx):
        episode, query, frames = self.pending.popleft()
        if episode != ep_idx or query != query_timestamps:
            raise ValueError("LeRobot video query order changed")
        return frames
