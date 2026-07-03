import torch
import torch.nn as nn
import torch.nn.functional as F

from slam_llm.trainer.trainer import Trainer


class SpokenQATrainer(Trainer):

    def __init__(
        self,
        *args,
        asr_weight=0.1,
        contrastive_weight=0.2,
        temperature=0.07,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.asr_weight = asr_weight
        self.contrastive_weight = contrastive_weight
        self.temperature = temperature

        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)

    ####################################################################
    # Answer-only CE
    ####################################################################

    def compute_answer_loss(
        self,
        logits,
        labels,
    ):

        shift_logits = logits[:, :-1].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        loss = self.ce_loss(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

        return loss

    ####################################################################
    # InfoNCE
    ####################################################################

    def compute_contrastive_loss(
        self,
        hidden_states,
        labels,
    ):
        """
        hidden_states:
            (B,T,H)

        labels:
            answer tokens are != -100
        """

        device = hidden_states.device

        embeddings = []

        for b in range(hidden_states.size(0)):

            mask = labels[b] != -100

            if mask.sum() == 0:
                embeddings.append(hidden_states[b, -1])
            else:
                embeddings.append(
                    hidden_states[b][mask].mean(0)
                )

        embeddings = torch.stack(embeddings)

        embeddings = F.normalize(embeddings, dim=-1)

        similarity = embeddings @ embeddings.T

        similarity /= self.temperature

        targets = torch.arange(
            similarity.size(0),
            device=device,
        )

        loss = F.cross_entropy(
            similarity,
            targets,
        )

        return loss

    ####################################################################
    # Auxiliary ASR
    ####################################################################

    def compute_asr_loss(
        self,
        model,
        batch,
    ):

        if "transcript_labels" not in batch:
            return torch.tensor(
                0.0,
                device=batch["labels"].device,
            )

        outputs = model(

            audio=batch["audio"],

            input_ids=batch["transcript_input_ids"],

            attention_mask=batch["transcript_attention_mask"],

            labels=batch["transcript_labels"],
        )

        return outputs.loss

    ####################################################################
    # Total loss
    ####################################################################

    def compute_loss(
        self,
        model,
        batch,
    ):

        outputs = model(

            audio=batch["audio"],

            input_ids=batch["input_ids"],

            attention_mask=batch["attention_mask"],

            labels=batch["labels"],

            output_hidden_states=True,

            return_dict=True,
        )

        qa_loss = outputs.loss

        hidden = outputs.hidden_states[-1]

        contrastive_loss = self.compute_contrastive_loss(
            hidden,
            batch["labels"],
        )

        asr_loss = self.compute_asr_loss(
            model,
            batch,
        )

        total_loss = (
            qa_loss
            + self.contrastive_weight * contrastive_loss
            + self.asr_weight * asr_loss
        )

        return {
            "loss": total_loss,
            "qa_loss": qa_loss.detach(),
            "contrastive_loss": contrastive_loss.detach(),
            "asr_loss": asr_loss.detach(),
        }
