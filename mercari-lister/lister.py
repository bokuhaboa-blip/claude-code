#!/usr/bin/env python3
"""メルカリ出品文ジェネレーター.

商品ごとのフォルダ（写真＋任意の memo.txt）を読み、Claude API で
タイトル・説明文・カテゴリ・状態・配送方法・価格の目安などを作って、
コピペしやすい Markdown と JSON に書き出す。

出品そのもの（メルカリへの投稿）は行わない。メルカリ公式アプリから
本人が投稿する前提。

使い方:
    python lister.py items/            # items/ 以下の未処理の商品をすべて処理
    python lister.py items/ --force    # 処理済みも作り直す
    python lister.py items/ --dry-run  # API を呼ばずに写真の読み込みだけ確認
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

import anthropic
from PIL import Image, ImageOps

try:  # iPhone の HEIC 写真に対応（入っていなければ JPEG/PNG のみ）
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

HERE = Path(__file__).resolve().parent
MODEL = os.environ.get("LISTING_MODEL", "claude-opus-5-5")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
MAX_PHOTOS = 10          # 1商品あたり API に送る枚数の上限
MAX_EDGE = 1568          # 長辺をこのサイズに縮小（これ以上大きくても精度は上がらない）
TITLE_LIMIT = 40         # メルカリの商品名の上限
DESCRIPTION_LIMIT = 1000  # メルカリの商品説明の上限

CONDITIONS = [
    "新品、未使用",
    "未使用に近い",
    "目立った傷や汚れなし",
    "やや傷や汚れあり",
    "傷や汚れあり",
    "全体的に状態が悪い",
]
SHIPPING_METHODS = [
    "らくらくメルカリ便",
    "ゆうゆうメルカリ便",
    "梱包・発送たのメル便",
    "その他",
]
DAYS_TO_SHIP = ["1~2日で発送", "2~3日で発送", "4~7日で発送"]

LISTING_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {
            "type": "string",
            "description": f"商品名。{TITLE_LIMIT}文字以内。ブランド・商品名・型番・色・サイズなど検索される語を前に。",
        },
        "description": {
            "type": "string",
            "description": f"商品説明。{DESCRIPTION_LIMIT}文字以内。",
        },
        "category_path": {
            "type": "string",
            "description": "メルカリのカテゴリ階層。例: メンズ > 靴 > スニーカー",
        },
        "brand": {"type": "string", "description": "ブランド名。わからなければ空文字。"},
        "condition": {"type": "string", "enum": CONDITIONS},
        "condition_reason": {
            "type": "string",
            "description": "その状態を選んだ根拠（写真で見えた傷・汚れなど）。",
        },
        "shipping_method": {"type": "string", "enum": SHIPPING_METHODS},
        "shipping_size": {
            "type": "string",
            "description": "おすすめの発送サイズ。例: ネコポス / ゆうパケットポスト / 宅急便コンパクト / 60サイズ",
        },
        "shipping_reason": {"type": "string", "description": "その発送方法・サイズを選んだ理由と送料の目安。"},
        "days_to_ship": {"type": "string", "enum": DAYS_TO_SHIP},
        "price_suggested": {"type": "integer", "description": "おすすめの出品価格（円、送料込み）。"},
        "price_low": {"type": "integer", "description": "早く売りたい場合の価格（円）。"},
        "price_high": {"type": "integer", "description": "強気の価格（円）。"},
        "price_reasoning": {"type": "string", "description": "価格の根拠と、送料・手数料10%を引いた手取りの目安。"},
        "price_drop_plan": {
            "type": "array",
            "items": {"type": "string"},
            "description": "売れなかったときの値下げ計画。例: 「3日後に◯円」",
        },
        "keywords": {
            "type": "array",
            "items": {"type": "string"},
            "description": "説明文の末尾に入れる検索キーワード（#なし）。5〜10個。",
        },
        "cover_photo": {"type": "string", "description": "1枚目（サムネイル）にすべき写真のファイル名と理由。"},
        "missing_photos": {
            "type": "array",
            "items": {"type": "string"},
            "description": "追加で撮るとよい写真（タグ、傷のアップ、型番、付属品など）。",
        },
        "seller_checks": {
            "type": "array",
            "items": {"type": "string"},
            "description": "出品前に出品者が実物で確認すべきこと（写真から確定できない点）。",
        },
        "prohibited_warning": {
            "type": "string",
            "description": "メルカリの禁止出品物・要注意品に当たる可能性があれば説明。なければ空文字。",
        },
    },
    "required": [
        "title", "description", "category_path", "brand", "condition",
        "condition_reason", "shipping_method", "shipping_size", "shipping_reason",
        "days_to_ship", "price_suggested", "price_low", "price_high",
        "price_reasoning", "price_drop_plan", "keywords", "cover_photo",
        "missing_photos", "seller_checks", "prohibited_warning",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = f"""あなたはメルカリで売れる出品ページを作るプロの出品代行者です。
出品者が撮った商品写真とメモから、そのままコピペして出品できる内容を作ります。

方針:
- 写真とメモから確認できる事実だけを書く。わからないこと（型番、サイズ、使用回数、購入時期など）を推測で断定しない。
  確定できない点は説明文に書かず seller_checks に入れる。
- 傷・汚れ・使用感は写真で見えたものを正直に書く。隠すと評価が下がりトラブルになる。
- 商品名は{TITLE_LIMIT}文字以内。ブランド名・商品名・型番・色・サイズなど検索される語を前に置き、
  【】や★などの装飾は最小限に。
- 説明文は{DESCRIPTION_LIMIT}文字以内。スマホで読みやすいよう短い段落と箇条書きで。構成は
  「あいさつ1行 → 商品の概要 → サイズ・仕様 → 状態（傷・汚れ） → 付属品 → 発送について → 注意書き → キーワード」。
  キーワードは末尾に「#キーワード」の形で並べる。
- 価格は日本のフリマ相場の知識から見積もる。ただしあなたはリアルタイムの相場を見られないので、
  price_reasoning に「メルカリで『売り切れ』に絞って検索して確認してください」と必ず添える。
- 送料込み（出品者負担）を前提に、商品の大きさから一番安く送れる方法を選ぶ。
- 偽ブランド品・医薬品・使用済み下着など、メルカリで禁止・制限されている物の可能性があれば prohibited_warning に書く。
- 出品者プロフィール（あれば）の内容は説明文の注意書きに反映する。プロフィールにないこと（喫煙・ペットの有無など）は書かない。
"""


def load_image(path: Path) -> tuple[str, str]:
    """画像を回転補正・縮小して JPEG の base64 にする。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        im.thumbnail((MAX_EDGE, MAX_EDGE))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
    return "image/jpeg", base64.standard_b64encode(buf.getvalue()).decode("ascii")


def find_photos(item_dir: Path) -> list[Path]:
    photos = sorted(
        p for p in item_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not HEIC_OK:
        heic = [p for p in photos if p.suffix.lower() in {".heic", ".heif"}]
        if heic:
            print(f"  ! HEIC 写真は pillow-heif がないと読めないので飛ばします: {[p.name for p in heic]}")
            photos = [p for p in photos if p not in heic]
    return photos


def build_content(item_dir: Path, photos: list[Path], profile: str) -> list[dict]:
    content: list[dict] = []
    for p in photos[:MAX_PHOTOS]:
        media_type, data = load_image(p)
        content.append({"type": "text", "text": f"写真: {p.name}"})
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        })
    memo_path = item_dir / "memo.txt"
    memo = memo_path.read_text(encoding="utf-8").strip() if memo_path.exists() else ""
    text = f"商品フォルダ名: {item_dir.name}\n\n出品者のメモ:\n{memo or '（なし）'}"
    if profile:
        text += f"\n\n出品者プロフィール:\n{profile}"
    text += "\n\nこの商品のメルカリ出品内容を作ってください。"
    content.append({"type": "text", "text": text})
    return content


def generate(client: anthropic.Anthropic, content: list[dict]) -> dict:
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        thinking={"type": "adaptive"},
        output_config={
            "effort": "medium",
            "format": {"type": "json_schema", "schema": LISTING_SCHEMA},
        },
        # 安全フィルタで断られたとき、サーバー側で別モデルに自動で振り直す
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": content}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude がこの商品の出品文の作成を断りました（禁止出品物の可能性があります）。")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("出力が長すぎて途中で切れました。もう一度試してください。")
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def to_markdown(item_name: str, d: dict) -> str:
    def bullets(items: list[str]) -> str:
        return "\n".join(f"- {x}" for x in items) if items else "- なし"

    warnings = []
    if len(d["title"]) > TITLE_LIMIT:
        warnings.append(f"商品名が {len(d['title'])} 文字です（上限 {TITLE_LIMIT}）。短くしてください。")
    if len(d["description"]) > DESCRIPTION_LIMIT:
        warnings.append(f"説明文が {len(d['description'])} 文字です（上限 {DESCRIPTION_LIMIT}）。")
    if d["prohibited_warning"]:
        warnings.append(f"出品可否の注意: {d['prohibited_warning']}")
    warn_md = "".join(f"> ⚠️ {w}\n" for w in warnings) + ("\n" if warnings else "")

    return f"""# {item_name}

{warn_md}## 商品名（{len(d['title'])}文字）
```
{d['title']}
```

## 商品の説明（{len(d['description'])}文字）
```
{d['description']}
```

## 出品設定
| 項目 | 内容 |
|---|---|
| カテゴリ | {d['category_path']} |
| ブランド | {d['brand'] or '（なし）'} |
| 商品の状態 | {d['condition']} |
| 配送料の負担 | 送料込み（出品者負担） |
| 配送の方法 | {d['shipping_method']}（{d['shipping_size']}） |
| 発送までの日数 | {d['days_to_ship']} |
| **販売価格** | **¥{d['price_suggested']:,}**（早く売るなら ¥{d['price_low']:,} / 強気なら ¥{d['price_high']:,}） |

## 判断の理由
- **状態:** {d['condition_reason']}
- **配送:** {d['shipping_reason']}
- **価格:** {d['price_reasoning']}

## 値下げ計画
{bullets(d['price_drop_plan'])}

## 写真
- **1枚目にする写真:** {d['cover_photo']}

追加で撮るとよい写真:
{bullets(d['missing_photos'])}

## 出品前に確認すること
{bullets(d['seller_checks'])}
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="メルカリの出品文を写真から作る")
    parser.add_argument("items_dir", type=Path, help="商品フォルダが並んだディレクトリ")
    parser.add_argument("--force", action="store_true", help="処理済みの商品も作り直す")
    parser.add_argument("--dry-run", action="store_true", help="API を呼ばずに写真の読み込みだけ確認")
    args = parser.parse_args()

    if not args.items_dir.is_dir():
        print(f"フォルダが見つかりません: {args.items_dir}", file=sys.stderr)
        return 1

    profile_path = HERE / "seller_profile.txt"
    profile = ""
    if profile_path.exists():  # 「#」で始まる行はコメントとして読み飛ばす
        lines = profile_path.read_text(encoding="utf-8").splitlines()
        profile = "\n".join(l for l in lines if not l.lstrip().startswith("#")).strip()

    item_dirs = sorted(p for p in args.items_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not item_dirs:
        print("商品フォルダがありません。items/<商品名>/ に写真を入れてください。")
        return 1

    client = None if args.dry_run else anthropic.Anthropic()
    done, skipped, failed = [], [], []

    for item_dir in item_dirs:
        out_md = item_dir / "listing.md"
        if out_md.exists() and not args.force:
            skipped.append(item_dir.name)
            continue
        photos = find_photos(item_dir)
        print(f"■ {item_dir.name}（写真 {len(photos)} 枚）")
        if not photos:
            print("  ! 写真がないので飛ばします")
            failed.append(item_dir.name)
            continue
        if len(photos) > MAX_PHOTOS:
            print(f"  ! 写真が {len(photos)} 枚あるので、先頭の {MAX_PHOTOS} 枚だけ使います")

        try:
            content = build_content(item_dir, photos, profile)
            if args.dry_run:
                print(f"  ✓ 写真を読み込めました（API は呼んでいません）")
                continue
            listing = generate(client, content)
        except (anthropic.AuthenticationError, TypeError):
            # TypeError: SDK が認証情報を何も見つけられなかったとき
            print("API キーが無効か未設定です。環境変数 ANTHROPIC_API_KEY を確認してください。", file=sys.stderr)
            return 1
        except anthropic.RateLimitError:
            print("  ! API の利用上限に達しました。しばらく待ってから再実行してください。", file=sys.stderr)
            failed.append(item_dir.name)
            break
        except anthropic.APIStatusError as e:
            print(f"  ! API エラー（{e.status_code}）: {e.message}", file=sys.stderr)
            failed.append(item_dir.name)
            continue
        except anthropic.APIConnectionError:
            print("  ! API に接続できませんでした。ネットワークを確認してください。", file=sys.stderr)
            failed.append(item_dir.name)
            continue
        except (RuntimeError, OSError, json.JSONDecodeError) as e:
            print(f"  ! {e}", file=sys.stderr)
            failed.append(item_dir.name)
            continue

        (item_dir / "listing.json").write_text(
            json.dumps(listing, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        out_md.write_text(to_markdown(item_dir.name, listing), encoding="utf-8")
        print(f"  ✓ {listing['title']} / ¥{listing['price_suggested']:,} → {out_md}")
        done.append(item_dir.name)

    # 全商品の一覧（スマホで見ながら出品する用）
    if not args.dry_run:
        rows = []
        for item_dir in item_dirs:
            j = item_dir / "listing.json"
            if j.exists():
                d = json.loads(j.read_text(encoding="utf-8"))
                rows.append(f"| [{item_dir.name}]({item_dir.name}/listing.md) | {d['title']} | ¥{d['price_suggested']:,} | {d['shipping_method']}（{d['shipping_size']}） |")
        if rows:
            summary = "# 出品リスト\n\n| 商品 | 商品名 | 価格 | 配送 |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"
            (args.items_dir / "出品リスト.md").write_text(summary, encoding="utf-8")

    print(f"\n完了 {len(done)} 件 / 処理済みで飛ばした {len(skipped)} 件 / 失敗 {len(failed)} 件")
    if failed:
        print("失敗: " + ", ".join(failed))
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
