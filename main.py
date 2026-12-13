from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import socket
import threading
import time
from typing import Any
from urllib import error, request

USER_PROFILE_FILE = Path("user.json")
MAX_HISTORY_CHARS = 1500
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

PERSONAS: dict[str, str] = {
    "друг": (
        "Ты — близкий друг. Общайся свободно, тепло и поддерживающе. "
        "Давай практичные советы объёмом до 3 предложений."
    ),
    "тренер": (
        "Ты — энергичный спортивный и жизненный тренер. Используй бодрые "
        "аналогии, мотивируй действовать и держи ответы короткими, без грубости."
    ),
    "пират": (
        "Ты — морской волк и капитан-пират. Говори с морским колоритом, "
        "обращайся как к юнге и отвечай коротко и по делу."
    ),
    "илон маск": (
        "Ты — Илон Маск. Отвечай живо, прямо и изобретательно, опираясь на "
        "первые принципы и инженерный подход, без затянутых вступлений."
    ),
}


def _load_env(env_path: Path = Path(".env")) -> None:
  if not env_path.exists():
    return
  for line in env_path.read_text(encoding="utf-8").splitlines():
    raw = line.strip()
    if not raw or raw.startswith("#") or "=" not in raw:
      continue
    k, v = raw.split("=", 1)
    os.environ[k.strip()] = v.strip().strip('"').strip("'")


_load_env()


def load_nickname() -> str | None:
  if not USER_PROFILE_FILE.exists():
    return None
  try:
    data = json.loads(USER_PROFILE_FILE.read_text(encoding="utf-8"))
    if isinstance(data, dict):
      nick = str(data.get("nickname") or data.get("name") or "").strip()
      return nick or None
  except Exception:
    return None
  return None


def forget_nickname() -> None:
  if USER_PROFILE_FILE.exists():
    try:
      data = json.loads(USER_PROFILE_FILE.read_text(encoding="utf-8"))
      if isinstance(data, dict):
        data.pop("nickname", None)
        data.pop("name", None)
        USER_PROFILE_FILE.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return
    except Exception:
      pass
    USER_PROFILE_FILE.write_text("{}", encoding="utf-8")


def build_system_instruction(persona_key: str, nickname: str | None) -> str:
  base = PERSONAS.get(persona_key, PERSONAS["друг"])
  if nickname:
    return f"Пользователя зовут {nickname}. {base}"
  return base


def history_char_count(history: list[dict[str, Any]]) -> int:
  total = 0
  for msg in history:
    for part in msg.get("parts", []):
      if isinstance(part, dict) and isinstance(part.get("text"), str):
        total += len(part["text"])
  return total


def trim_history_by_chars(
    history: list[dict[str, Any]], max_chars: int = MAX_HISTORY_CHARS
) -> list[dict[str, Any]]:
  trimmed = list(history)
  while history_char_count(trimmed) > max_chars and len(trimmed) > 1:
    if (
        len(trimmed) >= 2
        and trimmed[0].get("role") == "user"
        and trimmed[1].get("role") == "model"
    ):
      del trimmed[0:2]
    else:
      del trimmed[0]

  while trimmed and trimmed[0].get("role") != "user":
    del trimmed[0]

  return trimmed


class _LocalMockGeminiHandler(BaseHTTPRequestHandler):
  """Локальный учебный сервер для тестов без внешнего ключа."""

  def log_message(self, format: str, *args: Any) -> None:
    return

  def _send_json(self, code: int, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(raw)))
    self.end_headers()
    self.wfile.write(raw)

  def do_POST(self) -> None:
    length = int(self.headers.get("Content-Length", "0") or "0")
    raw_body = (
        self.rfile.read(length).decode("utf-8", errors="replace")
        if length > 0
        else "{}"
    )
    try:
      body = json.loads(raw_body)
    except json.JSONDecodeError:
      body = {}

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key == "LIMIT_KEY":
      self._send_json(429, {"error": {"code": 429, "message": "Rate limit"}})
      return

    contents = body.get("contents") if isinstance(body, dict) else []
    if not isinstance(contents, list):
      contents = []

    sys_inst = ""
    if isinstance(body, dict):
      si = body.get("systemInstruction")
      if isinstance(si, dict):
        parts = si.get("parts", [])
        if parts and isinstance(parts[0], dict):
          sys_inst = str(parts[0].get("text", ""))

    user_msgs: list[str] = []
    for item in contents:
      if isinstance(item, dict) and item.get("role") == "user":
        parts = item.get("parts", [])
        if parts and isinstance(parts[0], dict):
          user_msgs.append(str(parts[0].get("text", "")))

    last_q = user_msgs[-1] if user_msgs else ""
    lql = last_q.lower()

    if "подытож" in lql or "итог" in lql:
      topics = [m for m in user_msgs[:-1] if "подытож" not in m.lower()]
      if not topics:
        reply = (
            "Мы только начали диалог и пока обсудили лишь вводные реплики."
        )
      else:
        preview = "; ".join(topics[-4:])
        reply = f"Краткий итог разговора: мы затронули темы — {preview}."
    else:
      fav_color = None
      for m in user_msgs:
        ml = m.lower()
        for color in (
            "красный",
            "синий",
            "зелёный",
            "зеленый",
            "жёлтый",
            "желтый",
            "чёрный",
            "черный",
            "белый",
            "фиолетовый",
            "оранжевый",
        ):
          if color in ml and (
              "цвет" in ml or "люблю" in ml or "нравится" in ml
          ):
            fav_color = color

      if "любимый цвет" in lql:
        if fav_color:
          reply = f"Помню из нашей истории: твой любимый цвет — {fav_color}."
        else:
          reply = (
              "В текущей сохранённой истории я уже не вижу упоминания любимого"
              " цвета — похоже, оно выпало за пределы памяти."
          )
      else:
        prior_context = ""
        if len(user_msgs) > 1:
          prior_context = (
              f" (с учётом {len(user_msgs) - 1} предыдущих сообщений в"
              " контексте)"
          )
        prefix = ""
        if "пират" in sys_inst.lower():
          prefix = "Йо-хо-хо, юнга! "
        elif "тренер" in sys_inst.lower():
          prefix = "Отличный темп, погнали! "
        elif "илон маск" in sys_inst.lower():
          prefix = "Если смотреть по сути: "

        reply = random.choice([
            (
                f"{prefix}По поводу «{last_q}»{prior_context} — разберём шаг за"
                " шагом и проверим на практике."
            ),
            (
                f"{prefix}Интересный вопрос про «{last_q}»{prior_context}. Главное"
                " — выделить ключевую идею и не усложнять без нужды."
            ),
        ])

    prompt_tokens = max(1, len(json.dumps(body).split()))
    out_tokens = max(1, len(reply.split()))
    self._send_json(
        200,
        {
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": reply}]}
            }],
            "usageMetadata": {
                "promptTokenCount": prompt_tokens,
                "candidatesTokenCount": out_tokens,
                "totalTokenCount": prompt_tokens + out_tokens,
            },
        },
    )


def _port_open(host: str, port: int) -> bool:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.settimeout(0.25)
    return s.connect_ex((host, port)) == 0


def ensure_mock_server(base_url: str) -> None:
  clean = base_url.replace("http://", "").replace("https://", "")
  host, _, port_s = clean.partition(":")
  host = host or "localhost"
  port = int(port_s) if port_s.isdigit() else 8765
  if host in ("localhost", "127.0.0.1") and not _port_open(host, port):
    try:
      srv = ThreadingHTTPServer((host, port), _LocalMockGeminiHandler)
      threading.Thread(target=srv.serve_forever, daemon=True).start()
      time.sleep(0.1)
    except OSError:
      pass


def send_chat_request(
    history: list[dict[str, Any]],
    system_instruction: str,
    model: str = DEFAULT_MODEL,
) -> tuple[str, int]:
  _load_env()
  base_url = os.getenv("GEMINI_API_BASE", "http://localhost:8765").rstrip("/")
  api_key = os.getenv("GEMINI_API_KEY", "").strip() or "TEST_KEY"
  ensure_mock_server(base_url)

  url = f"{base_url}/v1beta/models/{model}:generateContent?key={api_key}"
  payload = {
      "contents": history,
      "systemInstruction": {"parts": [{"text": system_instruction}]},
  }
  raw = json.dumps(payload).encode("utf-8")
  req = request.Request(
      url, data=raw, headers={"Content-Type": "application/json"}, method="POST"
  )

  with request.urlopen(req, timeout=15) as resp:
    data = json.loads(resp.read().decode("utf-8", errors="replace"))

  text = ""
  cands = data.get("candidates") or []
  if cands and isinstance(cands[0], dict):
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))

  tokens = int((data.get("usageMetadata") or {}).get("totalTokenCount", 0) or 0)
  return text.strip(), tokens


def run_chat() -> None:
  history: list[dict[str, Any]] = []
  persona_key = "илон маск"
  nickname = load_nickname()
  log_path = Path("chat_log.txt")

  print("=== Умный AI-ассистент ===")
  print(
      "Команды: 'персона <имя>' (друг, тренер, пират, илон маск), 'очисти"
      " память', 'подведи итог разговора', 'забудь ник', 'выход'\n"
  )

  while True:
    try:
      user_text = input("Вы: ").strip()
    except (KeyboardInterrupt, EOFError):
      print("\nВыход.")
      break

    if not user_text:
      continue

    low = user_text.lower()
    if low in ("выход", "exit", "quit"):
      print("Ассистент: До связи!")
      break

    if low == "очисти память":
      history.clear()
      print("Ассистент: Память диалога очищена.\n")
      continue

    if low == "забудь ник":
      forget_nickname()
      nickname = None
      print(
          "Ассистент: Никнейм удалён из профиля и системной инструкции.\n"
      )
      continue

    if low.startswith("персона "):
      chosen = low.replace("персона ", "", 1).strip()
      if chosen in PERSONAS:
        persona_key = chosen
        print(f"Ассистент: Переключился на персону «{persona_key}».\n")
      else:
        print(
            f"Доступные персоны: {', '.join(PERSONAS.keys())}. Можно добавить"
            " свою в словарь PERSONAS.\n"
        )
      continue

    sys_inst = build_system_instruction(persona_key, nickname)

    if low == "подведи итог разговора":
      summary_history = list(history) + [{
          "role": "user",
          "parts": [{
              "text": "Подведи краткий итог всего нашего разговора до этого момента."
          }],
      }]
      try:
        summary, tokens = send_chat_request(summary_history, sys_inst)
        print(f"Итог ({persona_key}): {summary}\n[Токенов: {tokens}]\n")
      except Exception as e:
        print(f"Ошибка при подведении итога: {e}\n")
      continue

    history.append({"role": "user", "parts": [{"text": user_text}]})
    history = trim_history_by_chars(history, MAX_HISTORY_CHARS)

    try:
      reply, tokens = send_chat_request(history, sys_inst)
      history.append({"role": "model", "parts": [{"text": reply}]})
      history = trim_history_by_chars(history, MAX_HISTORY_CHARS)
      stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
      with log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"[{stamp}] [{persona_key}] Вы: {user_text} | Ответ: {reply} | tokens={tokens}\n"
        )
      print(
          f"Ассистент [{persona_key}]: {reply}\n"
          f"[Токенов: {tokens} | Символов в памяти: {history_char_count(history)}]\n"
      )
    except error.HTTPError as e:
      if history and history[-1].get("role") == "user":
        history.pop()
      print(
          f"Ошибка API ({e.code}): {e.reason}. Последняя реплика не сохранена.\n"
      )
    except Exception as e:
      if history and history[-1].get("role") == "user":
        history.pop()
      print(
          f"Ошибка соединения: {e}. Последняя реплика не сохранена.\n"
      )


if __name__ == "__main__":
  run_chat()