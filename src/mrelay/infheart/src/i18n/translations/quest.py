"""任务追踪 (the live tracker card) in the four-language catalogs.

Rows: (English, Simplified Chinese, Japanese, Korean); the Chinese is the source. ``MESSAGES`` are drawn by
``component/quest_tracker.py`` and the chat's task list, registered only in ``CONTEXT``. ``SETTINGS`` are the settings
row and the preference's name, registered in the Studio and preference contexts.
"""

CONTEXT = "InfHeartOSQuest"

MESSAGES = (
    # The note that pops above the card when an objective is done.
    ("Objective complete: {text}", "目标完成：{text}", "目標達成：{text}", "목표 완료: {text}"),
    # The whole list is done.
    ("Complete", "完成", "完了", "완료"),
    # Who works on an objective: a generation or a build in progress.
    ("Generating · {name}", "生成 · {name}", "生成 · {name}", "생성 · {name}"),
    ("Building · {name}", "建模 · {name}", "モデリング · {name}", "모델링 · {name}"),
    # A hero on an objective is still at work.
    ("Thinking", "思考中", "考え中", "생각 중"),
    # The chevron.
    ("Fold into one line (Esc)", "收成一行（Esc）", "1 行にたたむ（Esc）", "한 줄로 접기 (Esc)"),
    ("Show every objective", "展开全部目标", "すべての目標を表示", "모든 목표 펼치기"),
    # The one-line card's hover: a click opens it, a drag moves it.
    ("Click to open · drag to move", "点击展开 · 拖动可移动", "クリックで展開 · ドラッグで移動", "클릭해 펼치기 · 드래그해 이동"),
    ("Click to keep the phases open", "点击保持展开", "クリックで開いたままにする", "클릭해 펼친 채로 두기"),
    # A row: what a click does.
    ("Find it in the chat and select its objects", "在对话里定位，并选中相关物体", "チャットで探し、関連オブジェクトを選択",
     "대화에서 찾고 관련 오브젝트 선택"),
    ("Drag to move", "拖动可移动", "ドラッグで移動", "드래그해 이동"),
    # The chat's task list while its run is tracked.
    ("Tracking", "正在追踪", "追跡中", "추적 중"),
    ("Show the tracker card", "定位追踪卡", "トラッカーカードを表示", "추적 카드 보기"),
    # An external agent ended its turn with steps unchecked: how many, and each such step.
    ("{count} left", "还差 {count} 项", "残り {count} 件", "{count}개 남음"),
    ("Unconfirmed", "未确认", "未確認", "미확인"),
    ("Previous task", "上个任务", "前のタスク", "이전 작업"),
    ("Show the previous task", "展开上个任务", "前のタスクを表示", "이전 작업 보기"),
    ("Hide the previous task", "收起上个任务", "前のタスクを隠す", "이전 작업 숨기기"),
)

SETTINGS = (
    ("Objective sound", "目标完成提示音", "目標達成の効果音", "목표 완료 효과음"),
    ("A short sound when an objective is done", "完成一个目标时轻响一声", "目標をひとつ達成するたびに短い音",
     "목표를 하나 마칠 때마다 짧은 소리"),
)
