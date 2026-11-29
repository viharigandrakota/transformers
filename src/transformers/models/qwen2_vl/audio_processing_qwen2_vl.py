# Copyright 2026 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Whisper-compatible audio feature extraction for Qwen2-VL."""

import math
from collections.abc import Sequence

import numpy as np

from ...feature_extraction_sequence_utils import SequenceFeatureExtractor
from ...feature_extraction_utils import BatchFeature
from ...models.whisper.feature_extraction_whisper import WhisperFeatureExtractor
from ...utils import TensorType


class Qwen2VLAudioProcessor(SequenceFeatureExtractor):
    """Convert audio clips to fixed-size Whisper log-Mel chunks."""

    model_input_names = [
        "input_features",
        "audio_lengths",
        "audio_chunk_lengths",
        "audio_chunk_to_audio",
        "audio_chunk_counts",
    ]

    def __init__(
        self,
        feature_size: int = 128,
        sampling_rate: int = 16_000,
        chunk_length: int = 30,
        hop_length: int = 160,
        n_fft: int = 400,
        padding_value: float = 0.0,
        **kwargs,
    ):
        super().__init__(
            feature_size=feature_size,
            sampling_rate=sampling_rate,
            padding_value=padding_value,
            **kwargs,
        )
        self.chunk_length = chunk_length
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.chunk_num_samples = chunk_length * sampling_rate
        self.max_mel_frames = chunk_length * sampling_rate // hop_length
        self._whisper_feature_extractor = WhisperFeatureExtractor(
            feature_size=feature_size,
            sampling_rate=sampling_rate,
            hop_length=hop_length,
            chunk_length=chunk_length,
            n_fft=n_fft,
            padding_value=padding_value,
        )

    def to_dict(self):
        output = super().to_dict()
        output.pop("_whisper_feature_extractor", None)
        return output

    def fetch_audio(self, audio_url_or_urls, sampling_rate: int | None = None):
        """Decode audio inputs and normalize tuple inputs to the processor's sample rate."""
        target_sampling_rate = sampling_rate or self.sampling_rate

        # qwen_vl_utils.process_audio_info returns (waveform, sample_rate) pairs.
        if (
            isinstance(audio_url_or_urls, tuple)
            and len(audio_url_or_urls) == 2
            and isinstance(audio_url_or_urls[1], (int, np.integer))
        ):
            waveform, source_sampling_rate = audio_url_or_urls
            waveform = np.asarray(waveform, dtype=np.float32)
            if source_sampling_rate != target_sampling_rate:
                try:
                    import librosa
                except ImportError as exc:
                    raise ImportError(
                        "librosa is required to resample audio. Install it with `pip install librosa`."
                    ) from exc
                waveform = librosa.resample(
                    waveform, orig_sr=source_sampling_rate, target_sr=target_sampling_rate
                )
            return np.asarray(waveform, dtype=np.float32)

        if isinstance(audio_url_or_urls, list) and audio_url_or_urls and not isinstance(audio_url_or_urls[0], float):
            return [self.fetch_audio(audio, sampling_rate=target_sampling_rate) for audio in audio_url_or_urls]

        return super().fetch_audio(audio_url_or_urls, sampling_rate=target_sampling_rate)

    def __call__(
        self,
        audios: np.ndarray | Sequence[np.ndarray],
        sampling_rate: int | None = None,
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchFeature:
        return self.preprocess(audios, sampling_rate=sampling_rate, return_tensors=return_tensors, **kwargs)

    def preprocess(
        self,
        audios: np.ndarray | Sequence[np.ndarray],
        sampling_rate: int | None = None,
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchFeature:
        """Return ``[chunks, mel bins, fixed frames]`` plus per-clip chunk lengths."""
        if isinstance(audios, np.ndarray):
            if audios.ndim == 1:
                audios = [audios]
            elif audios.ndim == 2:
                audios = list(audios)
            else:
                raise ValueError(f"Audio must be a mono waveform or a batch of mono waveforms; got {audios.shape}.")
        elif not isinstance(audios, Sequence) or isinstance(audios, (str, bytes)):
            audios = [audios]

        if not audios:
            raise ValueError("At least one audio clip is required.")

        source_sampling_rate = sampling_rate or self.sampling_rate
        features = []
        chunk_lengths = []
        chunk_to_audio = []
        audio_lengths = []
        audio_chunk_counts = []

        for audio_idx, audio in enumerate(audios):
            if isinstance(audio, tuple) and len(audio) == 2 and isinstance(audio[1], (int, np.integer)):
                waveform = self.fetch_audio(audio, sampling_rate=self.sampling_rate)
            else:
                waveform = np.asarray(audio, dtype=np.float32)
                if source_sampling_rate != self.sampling_rate:
                    waveform = self.fetch_audio((waveform, source_sampling_rate), sampling_rate=self.sampling_rate)

            if waveform.ndim != 1:
                raise ValueError(f"Audio must be mono (1D); got shape {waveform.shape}.")
            if waveform.size == 0:
                raise ValueError(f"Audio clip {audio_idx} is empty.")

            clip_chunk_lengths = []
            for start in range(0, waveform.shape[0], self.chunk_num_samples):
                waveform_chunk = waveform[start : start + self.chunk_num_samples]
                valid_mel_frames = min(waveform_chunk.shape[0] // self.hop_length, self.max_mel_frames)
                padded_waveform = np.pad(
                    waveform_chunk,
                    (0, self.chunk_num_samples - waveform_chunk.shape[0]),
                    mode="constant",
                    constant_values=self.padding_value,
                )
                output = self._whisper_feature_extractor(
                    padded_waveform,
                    sampling_rate=self.sampling_rate,
                    padding="do_not_pad",
                    return_tensors="np",
                )
                log_mel = output["input_features"][0]
                log_mel = log_mel[:, : self.max_mel_frames]
                if log_mel.shape[-1] < self.max_mel_frames:
                    log_mel = np.pad(
                        log_mel,
                        ((0, 0), (0, self.max_mel_frames - log_mel.shape[-1])),
                        mode="constant",
                        constant_values=self.padding_value,
                    )

                # Whisper's second convolution has kernel=3, stride=2, padding=1.
                valid_encoder_positions = math.ceil(valid_mel_frames / 2)
                features.append(log_mel.astype(np.float32, copy=False))
                chunk_lengths.append(valid_encoder_positions)
                chunk_to_audio.append(audio_idx)
                clip_chunk_lengths.append(valid_encoder_positions)

            audio_chunk_counts.append(len(clip_chunk_lengths))
            audio_lengths.append(sum(clip_chunk_lengths))

        data = {
            "input_features": np.stack(features),
            "audio_lengths": np.asarray(audio_lengths, dtype=np.int64),
            "audio_chunk_lengths": np.asarray(chunk_lengths, dtype=np.int64),
            "audio_chunk_to_audio": np.asarray(chunk_to_audio, dtype=np.int64),
            "audio_chunk_counts": np.asarray(audio_chunk_counts, dtype=np.int64),
        }
        return BatchFeature(data=data, tensor_type=return_tensors)


__all__ = ["Qwen2VLAudioProcessor"]
