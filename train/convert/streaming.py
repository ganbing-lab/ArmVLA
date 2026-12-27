"""Streaming adapter for the pinned LeRobot 0.7.1 encoder."""
from collections import deque
from itertools import groupby

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.compute_stats import RunningQuantileStats, auto_downsample_height_width
from lerobot.datasets.video_utils import StreamingVideoEncoder


class OfflineEncoder(StreamingVideoEncoder):
    """LeRobot encodes single frames but omits their pixel statistics."""

    def start_episode(self, *args, **kwargs):
        self.first = {}
        super().start_episode(*args, **kwargs)

    def feed_frame(self, video_key, image):
        self.first[video_key] = image if video_key not in self.first else None
        super().feed_frame(video_key, image)

    def finish_episode(self):
        results = super().finish_episode()
        for key, (path, stats) in results.items():
            if stats is not None:
                continue
            image = self.first[key]
            if image is None:
                raise RuntimeError(f"Missing streaming statistics for {key}")
            # Match the upstream camera thread's pixel sampling, without adding a fake frame.
            pixels = auto_downsample_height_width(image.transpose(2, 0, 1))
            tracker = RunningQuantileStats()
            tracker.update(pixels.transpose(1, 2, 0).reshape(-1, 3))
            results[key] = (path, tracker.get_statistics())
        self.first.clear()
        return results


class OfflineDataset(LeRobotDataset):
    @staticmethod
    def _build_streaming_encoder(fps, rgb_encoder, depth_encoder, encoder_queue_maxsize,
                                 encoder_threads, drop_on_full=True):
        return OfflineEncoder(fps, rgb_encoder, depth_encoder, encoder_queue_maxsize,
                              encoder_threads, drop_on_full)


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
