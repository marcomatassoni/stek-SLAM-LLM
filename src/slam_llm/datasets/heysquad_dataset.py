import json
import os
from pathlib import Path

import torch
import torchaudio

from torch.utils.data import Dataset


class HeySquadDataset(Dataset):

    def __init__(
        self,
        root,
        split,
        tokenizer,
        processor,
        max_words=64,
        sample_rate=16000,
        prompt_template=None,
    ):
        self.root = Path(root)
        self.split = split

        self.tokenizer = tokenizer
        self.processor = processor

        self.max_words = max_words
        self.sample_rate = sample_rate

        if prompt_template is None:
            prompt_template = (
                "Answer the question using only the spoken passage.\n\n"
                "Question: {question}\n\n"
                "Answer:"
            )

        self.prompt_template = prompt_template

        annotation_file = self.root / f"{split}.json"

        self.samples = self.load_samples(annotation_file)

    #####################################################################

    def load_samples(self, annotation_file):

        with open(annotation_file, "r", encoding="utf8") as f:
            samples = json.load(f)

        return samples

    #####################################################################

    def load_audio(self, wav_path):

        waveform, sr = torchaudio.load(wav_path)

        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                sr,
                self.sample_rate,
            )

        waveform = waveform.mean(dim=0)

        features = self.processor(
            waveform,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )

        return features.input_features.squeeze(0)

    #####################################################################

    def tokenize_prompt(self, question):

        prompt = self.prompt_template.format(
            question=question,
        )

        tokens = self.tokenizer(
            prompt,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )

        return (
            prompt,
            tokens.input_ids.squeeze(0),
            tokens.attention_mask.squeeze(0),
        )

    #####################################################################

    def tokenize_answer(self, answer):

        answer = answer.strip()

        ids = self.tokenizer(
            answer,
            truncation=True,
            max_length=self.max_words,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        return ids

    #####################################################################

    def build_labels(
        self,
        prompt_ids,
        answer_ids,
    ):
        """
        Only compute CE on answer tokens.
        """

        input_ids = torch.cat(
            [prompt_ids, answer_ids],
            dim=0,
        )

        labels = input_ids.clone()

        labels[: len(prompt_ids)] = -100

        attention_mask = torch.ones_like(input_ids)

        return input_ids, attention_mask, labels

    #####################################################################

    def build_transcript(self, transcript):

        prompt = "Transcribe the spoken passage.\n\nTranscript:"

        prompt_ids = self.tokenizer(
            prompt,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        transcript_ids = self.tokenizer(
            transcript,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        ids = torch.cat(
            [prompt_ids, transcript_ids],
            dim=0,
        )

        labels = ids.clone()

        labels[: len(prompt_ids)] = -100

        mask = torch.ones_like(ids)

        return ids, mask, labels

    #####################################################################

    def __getitem__(self, idx):

        sample = self.samples[idx]

        audio = self.load_audio(
            self.root / sample["audio"]
        )

        _, prompt_ids, prompt_mask = self.tokenize_prompt(
            sample["question"]
        )

        answer_ids = self.tokenize_answer(
            sample["answer"]
        )

        (
            input_ids,
 init           attention_mask,
            labels,
        ) = self.build_labels(
            prompt_ids,
            answer_ids,
        )

        (
            transcript_ids,
            transcript_mask,
            transcript_labels,
        ) = self.build_transcript(
            sample["transcript"]
        )

        return {

            "id": sample["id"],

            "audio": audio,

            "audio_mask": torch.ones(
                audio.shape[-1],
                dtype=torch.long,
            ),

            "input_ids": input_ids,

            "attention_mask": attention_mask,

            "labels": labels,

            "transcript_input_ids": transcript_ids,

            "transcript_attention_mask": transcript_mask,

            "transcript_labels": transcript_labels,

            "question": sample["question"],

            "answer": sample["answer"],
        }

    #####################################################################

    def __len__(self):
        return len(self.samples)

    #####################################################################

    @staticmethod
    def collate_fn(batch):

        def pad(key, value=0):

            return torch.nn.utils.rnn.pad_sequence(
                [b[key] for b in batch],
                batch_first=True,
                padding_value=value,
            )

        return {

            "id": [b["id"] for b in batch],

            "audio": pad("audio"),

            "audio_mask": pad("audio_mask"),

            "input_ids": pad("input_ids"),

            "attention_mask": pad("attention_mask"),

            "labels": pad("labels", value=-100),

            "transcript_input_ids": pad("transcript_input_ids"),

            "transcript_attention_mask": pad(
                "transcript_attention_mask"
            ),

            "transcript_labels": pad(
                "transcript_labels",
                value=-100,
            ),

            "question": [b["question"] for b in batch],

            "answer": [b["answer"] for b in batch],
        }
