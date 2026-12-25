"""从官方配置生成 feature/types_gen.mbt：尺寸、阈值、类别改写、每一类的名称和说明。

    gen_types.py --model 模型目录

模型目录放 config.min.json 和 content_types_kb.min.json（python-v1.0.3 版）。
"""
import argparse
import json
import pathlib

OUT = pathlib.Path(__file__).resolve().parent.parent / "feature" / "types_gen.mbt"
# 模型输出之外，规则自己会用到的类型
SPECIAL = ("empty", "txt", "unknown", "undefined")
# 不看内容就能定的类型，按路径识别的调用方用
INODE = ("directory", "symlink")


def text(value):
    return json.dumps(value)


def record(label, info, indent):
    # 有几类的字段是空的，默认值照官方 Magika._load_content_types_kb
    defaults = {
        "mime_type": "text/plain" if info["is_text"] else "application/octet-stream",
        "group": "unknown",
        "description": label,
    }
    info = info | {k: v for k, v in defaults.items() if info[k] is None}
    fields = [
        f"label: {text(label)}",
        f"mime_type: {text(info['mime_type'])}",
        f"group: {text(info['group'])}",
        f"description: {text(info['description'])}",
        f"extensions: [{', '.join(map(text, info['extensions']))}]",
        f"is_text: {text(info['is_text'])}",
    ]
    return "{\n" + "".join(f"{indent}  {f},\n" for f in fields) + indent + "}"


def generate(config, kb):
    out = ["// 由 tools/gen_types.py 从 magika 1.0.3 的官方配置生成，不要手改。\n"]
    for name, key in (
        ("beg_size", "beg_size"),
        ("end_size", "end_size"),
        ("block_size", "block_size"),
        ("padding_token", "padding_token"),
        ("min_file_size_for_dl", "min_file_size_for_dl"),
    ):
        out.append(f"///|\nlet {name} : Int = {config[key]}\n")
    out.append(f"///|\nlet medium_confidence_threshold : Double = {config['medium_confidence_threshold']}\n")
    for label in SPECIAL:
        out.append(f"///|\nlet type_{label} : ContentType = {record(label, kb[label], '')}\n")
    for label in INODE:
        out.append(f"///|\npub let {label}_type : ContentType = {record(label, kb[label], '')}\n")
    entries = "".join(f"  {record(label, kb[label], '  ')},\n" for label in config["target_labels_space"])
    out.append(f"///|\n/// 下标就是模型输出的下标。\nlet model_types : ReadOnlyArray[ContentType] = [\n{entries}]\n")
    arms = "".join(f"    {text(k)} => {v}\n" for k, v in config["thresholds"].items())
    out.append(
        "///|\nfn high_confidence_threshold(label : String) -> Double {\n"
        f"  match label {{\n{arms}    _ => medium_confidence_threshold\n  }}\n}}\n"
    )
    arms = "".join(f"    {text(k)} => type_{v}\n" for k, v in config["overwrite_map"].items())
    out.append(
        "///|\n/// 有些模型类别不直接报给用户。\nfn overwrite(t : ContentType) -> ContentType {\n"
        f"  match t.label {{\n{arms}    _ => t\n  }}\n}}\n"
    )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model", type=pathlib.Path)
    a = ap.parse_args()
    config = json.loads((a.model / "config.min.json").read_text(encoding="utf-8"))
    kb = json.loads((a.model / "content_types_kb.min.json").read_text(encoding="utf-8"))
    OUT.write_text(generate(config, kb), encoding="utf-8")


if __name__ == "__main__":
    main()
