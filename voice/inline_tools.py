"""Declarations of the tools Mark-LVIII kept inside its own engine (memory, undo,
vision, monitors, shutdown, system status). Taken verbatim from its main.py so the
model reads the same descriptions the original was tuned with; the code behind them
is in voice/mark_host.py.
"""

INLINE_TOOLS = [
    {
        "name": "system_status",
        "description": "Returns real-time system metrics: CPU usage, RAM, GPU load, CPU temperature, "
        "uptime, and process count. Use when the user asks about computer performance, "
        "temperature, memory, or resource usage.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "screen_process",
        "description": "Captures the screen or webcam image and lets you analyze it. MUST be called when "
        "user asks what is on screen, what you see, look at camera, analyze my screen, "
        "etc. You have NO visual ability without this tool. After the image is captured "
        "it is sent directly to you — describe what you see and answer the user's "
        "question. When using camera: the live view stays open until user says close it "
        "or calls close_camera.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "angle": {
                    "type": "STRING",
                    "description": "'screen' to capture display, 'camera' "
                    "for webcam. Default: 'screen'",
                },
                "text": {
                    "type": "STRING",
                    "description": "The question or instruction about the captured image",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "close_camera",
        "description": "Closes the live camera view shown on screen. Call when the user says (in ANY "
        "language): close camera, stop camera, turn off camera, that's creepy, etc.",
        "parameters": {"type": "OBJECT", "properties": {}, "required": []},
    },
    {
        "name": "manage_monitor",
        "description": "Add, remove, or list background monitoring topics. JARVIS checks these topics "
        "once a day and alerts the user when there is a new development. Use 'add' when "
        "the user says 'monitor X', 'track X', 'follow X'. Use 'remove' when the user "
        "says 'stop monitoring X'. Use 'list' when the user asks what is being monitored. "
        "Do NOT add crypto, financial, or trading topics.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "action": {"type": "STRING", "description": "add | remove | list"},
                "topic": {
                    "type": "STRING",
                    "description": "Topic to monitor or stop monitoring "
                    "(e.g. 'space exploration', 'AI news')",
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "shutdown_jarvis",
        "description": "Shuts the assistant's program down completely - it closes at once. Only when the "
        "user explicitly asks to quit, close, exit or turn off the assistant itself "
        "('shut down', 'close Jarvis', 'exit'), in any language. NOT for thanks, 'that's "
        "all', 'bye', 'see you' or the end of a topic: then just answer briefly - the "
        "assistant stays on.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "save_memory",
        "description": "Save an important personal fact about the user to long-term memory. Call this "
        "silently whenever the user STATES something about themselves or their life worth "
        "remembering: name, age, city, job, preferences, hobbies, relationships, "
        "projects, or future plans. A question they ask or a task they give is not such a "
        "fact, and neither is the conversation itself - a greeting, what was just asked, "
        "how it went. Do NOT call for: weather, reminders, searches, or one-time "
        "commands. Do NOT announce that you are saving — just call it silently. Values "
        "must be in English regardless of the conversation language.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "category": {
                    "type": "STRING",
                    "description": "identity — name, age, birthday, city, "
                    "job, language, nationality | "
                    "preferences — favorite "
                    "food/color/music/film/game/sport, "
                    "hobbies | projects — active projects, "
                    "goals, things being built | "
                    "relationships — friends, family, "
                    "partner, colleagues | wishes — future "
                    "plans, things to buy, travel dreams | "
                    "notes — habits, schedule, anything "
                    "else worth remembering",
                },
                "key": {
                    "type": "STRING",
                    "description": "Short snake_case key (e.g. name, favorite_food, sister_name)",
                },
                "value": {
                    "type": "STRING",
                    "description": "Concise value in English (e.g. Fatih, pizza, older sister)",
                },
            },
            "required": ["category", "key", "value"],
        },
    },
    {
        "name": "recall_memory",
        "description": "Look up a fact you have stored about the user but which is NOT in the memory "
        "block of your system prompt. The prompt lists the keys it did not have room for "
        "under '[ALSO REMEMBERED]' — if the user asks about anything named there, call "
        "this FIRST. Also call it before saying you do not know something personal, and "
        "when the user asks what you remember about them (leave query empty for "
        "everything). This is a local file search: it is instant and costs nothing.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "Keyword to search for — a name, a topic, "
                    "a category (e.g. 'ayse', 'coffee', "
                    "'projects'). Leave empty to list "
                    "everything stored.",
                }
            },
            "required": [],
        },
    },
    {
        "name": "undo",
        "description": "Reverse the last change YOU made to this computer — a file you moved, renamed, "
        "created or wrote, or a setting you changed such as volume, brightness, dark mode "
        "or WiFi. Call this whenever the user says undo, revert, take it back, put it "
        "back, cancel that, or tells you that you did the wrong thing, in ANY language. "
        "Use action='list' when they ask what can be undone. This only covers your own "
        "actions — it is not the Ctrl+Z of whatever application is on screen (that is "
        "computer_settings with action 'undo').",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "action": {
                    "type": "STRING",
                    "description": "undo (default) — reverse the last "
                    "change | list — show what can be "
                    "undone",
                }
            },
            "required": [],
        },
    },
]
