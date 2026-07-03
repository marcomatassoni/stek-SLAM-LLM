import torch
from tqdm import tqdm

from slam_llm.utils.metrics import compute_qa_metrics


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    tokenizer,
    device,
    generation_kwargs=None,
):
    """
    Evaluate Spoken Question Answering model.

    Returns
    -------
    {
        "exact_match": float,
        "f1": float
    }
    """

    model.eval()

    predictions = []
    references = []

    if generation_kwargs is None:
        generation_kwargs = dict(
            max_new_tokens=32,
            do_sample=False,
            num_beams=1,
        )

    for batch in tqdm(dataloader):

        audio = batch["audio"].to(device)

        audio_mask = batch["audio_mask"].to(device)

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        outputs = model.generate(
            audio=audio,
            audio_mask=audio_mask,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_kwargs,
        )

        decoded = tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
        )

        labels = batch["labels"]

        references.extend(
            tokenizer.batch_decode(
                labels,
                skip_special_tokens=True,
            )
        )

        predictions.extend(decoded)

    return compute_qa_metrics(
        predictions,
        references,
    )

