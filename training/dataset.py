import torch
from torch.utils.data import Dataset


class PretrainDataset(Dataset):
    """Lazy next-token windows; non-overlapping target windows by default to avoid duplicate token work."""
    def __init__(self, token_ids, max_length=2048, stride=None):
        self.token_ids = token_ids
        self.max_length = int(max_length)
        self.stride = int(stride or self.max_length)
        if self.max_length < 2 or self.stride < 1:
            raise ValueError("max_length 必须至少为 2，stride 必须大于 0")
        if len(token_ids) < 2:
            self.starts = []
        elif len(token_ids) <= self.max_length + 1:
            self.starts = [0]
        else:
            # Keep fixed-size windows and avoid replaying overlapping target tokens.
            # A short tail is dropped rather than creating a highly-overlapping final window.
            last_start = len(token_ids) - (self.max_length + 1)
            self.starts = list(range(0, last_start + 1, self.stride))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start = self.starts[idx]
        chunk = torch.tensor(self.token_ids[start:start + self.max_length + 1], dtype=torch.long)
        return chunk[:-1], chunk[1:]


class SFTChatDataset(Dataset):
    """Multi-turn chat SFT; supervise assistant tokens only."""
    def __init__(self, data_list, tokenizer, max_length=2048):
        self.examples, self.labels = [], []
        for item in data_list:
            if not isinstance(item, dict):
                continue
            messages = item.get("messages")
            if messages is None:
                if "user" not in item or "assistant" not in item:
                    continue
                messages = [{"role": "user", "content": item["user"]},
                            {"role": "assistant", "content": item["assistant"]}]
            if not isinstance(messages, list):
                continue

            pieces = []
            for message in messages:
                if not isinstance(message, dict):
                    continue
                role = message.get("role", "user")
                content = str(message.get("content", "")).strip()
                if role not in {"system", "user", "assistant"} or not content:
                    continue
                header = tokenizer.encode(f"<|im_start|>{role}\n").ids
                body = tokenizer.encode(content).ids
                ending = tokenizer.encode("<|im_end|>\n").ids
                pieces.append({"role": role, "header": header, "body": body, "ending": ending})

            if not pieces or not any(p["role"] == "user" for p in pieces) or not any(p["role"] == "assistant" for p in pieces):
                continue
            max_tokens = max_length + 1

            def total_len(parts):
                return sum(len(p["header"]) + len(p["body"]) + len(p["ending"]) for p in parts)

            # Drop oldest complete turns first; preserve the newest context.
            while len(pieces) > 2 and total_len(pieces) > max_tokens:
                if pieces[0]["role"] == "system":
                    pieces.pop(0)
                elif len(pieces) >= 4 and pieces[0]["role"] == "user" and pieces[1]["role"] == "assistant":
                    pieces = pieces[2:]
                else:
                    pieces.pop(0)

            if total_len(pieces) > max_tokens:
                fixed = sum(len(p["header"]) + len(p["ending"]) for p in pieces)
                room = max(0, max_tokens - fixed)
                assistant_parts = [p for p in pieces if p["role"] == "assistant"]
                user_parts = [p for p in pieces if p["role"] == "user"]
                if assistant_parts and user_parts:
                    target = assistant_parts[-1]
                    target_keep = min(len(target["body"]), max(1, room * 2 // 3))
                    target["body"] = target["body"][:target_keep]
                    room -= target_keep
                    for user_part in reversed(user_parts):
                        keep = min(len(user_part["body"]), max(0, room))
                        user_part["body"] = user_part["body"][-keep:] if keep else []
                        room -= keep
                        if room <= 0:
                            break
                    keep_body = {id(part) for part in user_parts}
                    keep_body.add(id(target))
                    for part in pieces:
                        if id(part) in keep_body:
                            continue
                        part["body"] = []
                else:
                    part = pieces[-1]
                    room = max(0, max_tokens - len(part["header"]) - len(part["ending"]))
                    part["body"] = part["body"][:room]

            ids, labels = [], []
            for part in pieces:
                header, body, ending = part["header"], part["body"], part["ending"]
                piece_ids = header + body + ending
                piece_labels = ([-100] * len(header) + body + ending
                                if part["role"] == "assistant" else [-100] * len(piece_ids))
                ids.extend(piece_ids)
                labels.extend(piece_labels)

            if len(ids) >= 2 and any(v != -100 for v in labels[1:]):
                self.examples.append(ids[:-1])
                self.labels.append(labels[1:])

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return (torch.tensor(self.examples[idx], dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.long))
