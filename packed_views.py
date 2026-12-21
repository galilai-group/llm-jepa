"""Pack independent causal views without changing their token-level objective."""

import torch


def pack_views(
    inputs: dict[str, torch.Tensor], last_token: int
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    if last_token >= 0:
        raise ValueError("last_token must be a negative offset from the end of a view.")
    suffixes = ("", "_user", "_assistant")
    lengths = {}
    views = {}
    for suffix in suffixes:
        ids = inputs["input_ids" + suffix]
        labels = inputs["labels" + suffix]
        attention = inputs["attention_mask" + suffix]
        if ids.ndim != 2 or labels.shape != ids.shape or attention.shape != ids.shape:
            raise ValueError("Each view must have matching two-dimensional IDs, labels and attention.")
        if not torch.all((attention == 0) | (attention == 1)):
            raise ValueError("View attention masks must be binary.")
        lengths[suffix] = attention.sum(-1).long()
        if torch.any(lengths[suffix] < -last_token):
            raise ValueError("Every view must contain the selected last_token.")
        views[suffix] = [
            (ids[row, attention[row].bool()], labels[row, attention[row].bool()])
            for row in range(ids.shape[0])
        ]
    batch_size = inputs["input_ids"].shape[0]
    if any(len(views[suffix]) != batch_size for suffix in suffixes):
        raise ValueError("All views must have the same batch size.")
    packed_lengths = lengths["_user"] + lengths["_assistant"]
    width = max(inputs["input_ids"].shape[1], int(packed_lengths.max()))
    ids = inputs["input_ids"].new_zeros((2 * batch_size, width))
    labels = inputs["labels"].new_full((2 * batch_size, width), -100)
    positions = torch.zeros_like(ids)
    mask = torch.full(
        (2 * batch_size, 1, width, width),
        -torch.inf,
        dtype=torch.float32,
        device=ids.device,
    )
    # Ignored padding queries still need a finite softmax, including in float16.
    mask.diagonal(dim1=-2, dim2=-1).fill_(0)
    for row in range(batch_size):
        for suffix, output_row, start in (
            ("", row, 0),
            ("_user", row + batch_size, 0),
            ("_assistant", row + batch_size, int(lengths["_user"][row])),
        ):
            view_ids, view_labels = views[suffix][row]
            length = len(view_ids)
            end = start + length
            ids[output_row, start:end] = view_ids
            labels[output_row, start:end] = view_labels
            positions[output_row, start:end] = torch.arange(length, device=ids.device)
            causal = torch.ones((length, length), dtype=torch.bool, device=ids.device).tril()
            mask[output_row, 0, start:end, start:end].masked_fill_(causal, 0)
    user_index = lengths["_user"] + last_token
    assistant_index = packed_lengths + last_token
    return {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": mask,
        "position_ids": positions,
    }, user_index, assistant_index
