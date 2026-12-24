"""Creation methods: the chat's mode-menu submenu, the settings row's hover cards, the tools that build in the
background and the notes a scene build's objects carry when they fail.

Rows: (English, Simplified Chinese, Japanese, Korean). The Chinese is the source a translation is judged against.
Registered in the default, Studio and property contexts like ``studio_modes``.
"""

MESSAGES = (
    # The chat's mode menu: "Creation method" and its five methods.
    ("Creation method (this chat)", "创建方式（本对话）", "作成方法（この会話）", "만드는 방식(이 대화)"),
    ("New chats keep your last choice; Settings holds the default.", "新对话沿用上次的选择；设置页是默认值。",
     "新しい会話は前回の選択を引き継ぎます。既定値は設定で決めます。",
     "새 대화는 마지막 선택을 이어받으며, 기본값은 설정에서 정합니다."),
    ("Live modeling", "前台建模", "ライブモデリング", "실시간 모델링"),
    ("Background Blender", "后台 Blender", "バックグラウンド Blender", "백그라운드 Blender"),
    ("Background Forma (beta)", "后台 Forma (beta)", "バックグラウンド Forma (beta)",
     "백그라운드 Forma (beta)"),
    ("Chosen per object: a route you name › edits and layout › exact sizes › shape-defined › heavy computation",
     "按物体自动选：点名 › 改现有/布局 › 精确尺寸 › 靠外形 › 计算重",
     "物体ごとに自動で選択：指定 › 既存の編集・配置 › 正確な寸法 › 形が決め手 › 重い計算",
     "물체마다 자동 선택: 지정 › 기존 편집·배치 › 정확한 크기 › 형태 중심 › 무거운 계산"),
    ("Generates everything it can; uses Genesis CP", "能生成的都生成；消耗 Genesis CP",
     "生成できるものはすべて生成します。Genesis CP を消費します", "생성할 수 있는 것은 모두 생성하며 Genesis CP를 사용합니다"),
    ("Builds step by step in your scene, where you can watch", "在你的场景里一步步搭，过程看得见",
     "シーンの中で一歩ずつ作り、過程を見られます", "장면 안에서 한 단계씩 만들며 과정을 볼 수 있습니다"),
    ("Builds in a background Blender behind a modeling placeholder", "后台 Blender 里建，先放建模占位",
     "バックグラウンドの Blender で作り、先にモデリング用の仮置きを置きます",
     "백그라운드 Blender에서 만들고, 먼저 모델링 자리 표시를 둡니다"),
    ("Forma builds parts to size behind a modeling placeholder", "Forma 按尺寸建零件，先放建模占位",
     "Forma が寸法どおりに部品を作り、先にモデリング用の仮置きを置きます",
     "Forma가 크기에 맞춰 부품을 만들고, 먼저 모델링 자리 표시를 둡니다"),
    ("Cannot start a background Blender on this computer", "这台电脑启动不了后台 Blender",
     "このコンピューターではバックグラウンドの Blender を起動できません",
     "이 컴퓨터에서는 백그라운드 Blender를 시작할 수 없습니다"),
    ("Needs a Mac with Apple silicon or Windows x64", "需要 Apple 芯片 Mac 或 Windows x64",
     "Apple シリコン搭載の Mac か Windows x64 が必要です", "Apple 실리콘 Mac 또는 Windows x64가 필요합니다"),
    ("Forma is not available in this install", "这个安装里没有 Forma", "このインストールには Forma がありません",
     "이 설치에는 Forma가 없습니다"),
    ("Build “{name}” again with the same sizes", "重新建「{name}」，尺寸不变", "「{name}」を同じ寸法で作り直して",
     "'{name}'을 같은 크기로 다시 만들어 줘"),
    # Settings: the Creation method row and each method's hover card.
    ("New chats start with this; change it anytime in a chat's mode menu.",
     "新对话从这里开始；随时可在对话的模式菜单里改。",
     "新しい会話はこの方法で始まります。会話のモードメニューでいつでも変えられます。",
     "새 대화는 이 방식으로 시작하며, 대화의 모드 메뉴에서 언제든 바꿀 수 있습니다."),
    ("Chosen per object, the first that fits:\n① A route you name → as named\n② Edits, layout and simple shapes → "
     "in the scene\n③ Exact sizes, holes and fitting parts → Forma\n④ Defined by their look (characters, animals, "
     "plants) → generation\n⑤ Heavy computation (geometry nodes, hundreds of instances) → background Blender\n⑥ "
     "Anything else → in the scene",
     "每个物体自动选，先中先用：\n① 你点名 → 照做\n② 改现有、布局、简单形状 → 前台\n③ 精确尺寸、开孔、零件配合 → Forma\n"
     "④ 靠外形（角色、动物、植物）→ 生成\n⑤ 计算重（几何节点、上百实例）→ 后台 Blender\n⑥ 其余 → 前台",
     "物体ごとに、最初に当てはまるものを使います：\n① 指定がある → そのとおり\n② 既存の編集・配置・単純な形 → シーン内で\n"
     "③ 正確な寸法・穴・部品の組み合わせ → Forma\n④ 形が決め手（キャラクター、動物、植物）→ 生成\n"
     "⑤ 重い計算（ジオメトリノード、数百のインスタンス）→ バックグラウンド Blender\n⑥ その他 → シーン内で",
     "물체마다 먼저 맞는 방식을 씁니다:\n① 지정한 방식 → 그대로\n② 기존 편집·배치·단순한 형태 → 장면 안에서\n"
     "③ 정확한 크기·구멍·부품 결합 → Forma\n④ 형태가 핵심(캐릭터, 동물, 식물) → 생성\n"
     "⑤ 무거운 계산(지오메트리 노드, 수백 개 인스턴스) → 백그라운드 Blender\n⑥ 그 밖 → 장면 안에서"),
    ("Objects that can be generated are made with AI generation; layout and floors are built directly. Spends "
     "Genesis CP and asks you first.",
     "能生成的物体都用 AI 生成；布局、地面直接搭。消耗 Genesis CP，先请你确认。",
     "生成できる物体は AI 生成で作り、レイアウトや床は直接作ります。Genesis CP を消費し、先に確認を求めます。",
     "생성할 수 있는 물체는 AI 생성으로 만들고, 레이아웃과 바닥은 직접 만듭니다. Genesis CP를 사용하며 먼저 확인을 요청합니다."),
    ("Builds step by step in your scene, where you can watch (clearest with Demo). Generates only when you ask.",
     "在你的场景里一步步搭，过程看得见（配合「演示」最直观）。只在你要求时生成。",
     "シーンの中で一歩ずつ作り、過程を見られます（「デモ」と組み合わせると最もわかりやすい）。生成は頼まれたときだけです。",
     "장면 안에서 한 단계씩 만들며 과정을 볼 수 있습니다('데모'와 함께 쓰면 가장 잘 보입니다). 요청할 때만 생성합니다."),
    ("Builds in another Blender in the background. A modeling placeholder stands in the scene first; the result "
     "lands in one step and undoes in one step, and you keep working meanwhile.",
     "在另一个后台 Blender 里建。场景里先放建模占位，做好后一步放入、一步撤销；期间你可以继续操作场景。",
     "別のバックグラウンド Blender で作ります。シーンには先にモデリング用の仮置きを置き、完成品は 1 回で配置、1 回で取り消せます。"
     "その間もシーンの作業を続けられます。",
     "다른 백그라운드 Blender에서 만듭니다. 장면에는 먼저 모델링 자리 표시를 두고, 완성되면 한 번에 넣고 한 번에 되돌릴 수 "
     "있습니다. 그동안에도 장면 작업을 계속할 수 있습니다."),
    ("Forma builds parts and assemblies to size, checks sizes, holes and fits, then lands them in one step. A "
     "modeling placeholder stands in the scene first. Needs a Mac with Apple silicon or Windows x64.",
     "用 Forma 按尺寸建零件和装配体，检查尺寸、开孔和配合后一步放入。场景里先放建模占位。需要 Apple 芯片 Mac 或 Windows x64，"
     "其他机器灰掉。",
     "Forma で部品と組立品を寸法どおりに作り、寸法・穴・はめ合いを確認してから 1 回で配置します。シーンには先にモデリング用の"
     "仮置きを置きます。Apple シリコン搭載の Mac か Windows x64 が必要です。",
     "Forma로 부품과 조립품을 크기에 맞춰 만들고, 크기·구멍·결합을 확인한 뒤 한 번에 넣습니다. 장면에는 먼저 모델링 자리 "
     "표시를 둡니다. Apple 실리콘 Mac 또는 Windows x64가 필요합니다."),
    # Tool approval titles and what landing a background build needs.
    ("Build in a background Blender", "在后台 Blender 中建模", "バックグラウンドの Blender でモデリング",
     "백그라운드 Blender에서 모델링"),
    ("Switch Blender to Object Mode to land the background build.", "请把 Blender 切到物体模式，后台建好的模型才能放入。",
     "バックグラウンドで作ったモデルを配置するには、Blender をオブジェクトモードに切り替えてください。",
     "백그라운드에서 만든 모델을 넣으려면 Blender를 오브젝트 모드로 전환하세요."),
    ("Change scene slot routes", "调整场景槽位做法", "シーンスロットの作り方を変更", "장면 슬롯 제작 방식 변경"),
    # Why a scene build's object did not land (its hover card in the build's list): the first line of a slot's note
# is one of these, any detail after it stays as it came.
    ("Could not capture the reference image (needs an open 3D Viewport)", "未能截取参考图（需要打开 3D 视口）",
     "参照画像を取得できませんでした（3D ビューポートを開いておく必要があります）",
     "참조 이미지를 캡처하지 못했습니다(3D 뷰포트가 열려 있어야 합니다)"),
    ("Could not get a price", "询价失败", "価格を取得できませんでした", "가격을 가져오지 못했습니다"),
    ("The generation batch could not start", "生成批次未能启动", "生成バッチを開始できませんでした",
     "생성 배치를 시작하지 못했습니다"),
    ("The model task ended without a local file", "模型任务结束但没有本地文件", "モデルのタスクはローカルファイルなしで終了しました",
     "모델 작업이 로컬 파일 없이 끝났습니다"),
    ("Another Blender file was opened; the model did not land", "已经打开了另一个 Blender 文件，模型没有落地",
     "別の Blender ファイルが開かれたため、モデルは配置されませんでした",
     "다른 Blender 파일이 열려 모델이 놓이지 않았습니다"),
    ("Timed out waiting to land", "等待落地超时", "配置待ちがタイムアウトしました", "놓기를 기다리다 시간이 초과되었습니다"),
    ("The model could not land", "模型未能落地", "モデルを配置できませんでした", "모델을 놓지 못했습니다"),
    ("Generation failed", "生成失败", "生成に失敗しました", "생성 실패"),
    ("Rebuilt at the real size", "已按实际尺寸重建", "実際の寸法で作り直しました", "실제 크기로 다시 만들었습니다"),
    ("Rebuilding at the real size", "正在按实际尺寸重建", "実際の寸法で作り直しています", "실제 크기로 다시 만드는 중"),
    ("Could not rebuild at the real size; the Agent can fix it", "没能按实际尺寸重建；可让 Agent 修正",
     "実際の寸法で作り直せませんでした。Agent に直してもらえます",
     "실제 크기로 다시 만들지 못했습니다. Agent에게 고치게 할 수 있습니다"),
)

# Placeholder state words, in the guide context the placeholder's label reads (component/generation_placeholder_view).
GUIDE_MESSAGES = (
    ("Planning sizes", "规划尺寸", "寸法を計画中", "크기 계획 중"),
    ("Agent writing the script", "Agent 写脚本", "Agent がスクリプトを作成中", "Agent가 스크립트 작성 중"),
    ("Forma running", "Forma 运行", "Forma 実行中", "Forma 실행 중"),
    ("Background Blender running", "后台 Blender 运行", "バックグラウンド Blender 実行中", "백그라운드 Blender 실행 중"),
    ("Generating", "生成中", "生成中", "생성 중"),
    ("Draft {draft} · {parts} parts", "第 {draft} 稿 · {parts} 个零件", "第 {draft} 稿 · 部品 {parts} 個",
     "{draft}번째 초안 · 부품 {parts}개"),
    ("Draft {draft}", "第 {draft} 稿", "第 {draft} 稿", "{draft}번째 초안"),
    ("Checking the sizes", "检查尺寸", "寸法を確認中", "크기 확인 중"),
    ("Waiting for your OK", "等你确认放入", "配置の確認待ち", "넣기 확인 대기 중"),
    ("Placed · undo with ⌘Z", "已放入 · ⌘Z 撤销", "配置済み · ⌘Z で取り消し", "넣음 · ⌘Z로 실행 취소"),
    ("No sign of life for {seconds} s", "{seconds} 秒无动静", "{seconds} 秒間反応なし", "{seconds}초 동안 반응 없음"),
    ("Forma stopped", "Forma 已中断", "Forma が停止しました", "Forma 중단됨"),
    ("Background Blender stopped", "后台 Blender 已中断", "バックグラウンド Blender が停止しました", "백그라운드 Blender 중단됨"),
    ("Generation stopped", "生成已中断", "生成が停止しました", "생성 중단됨"),
    ("No progress for 90 s", "90 秒没有进展，已停止", "90 秒間進展がないため停止しました", "90초 동안 진행이 없어 중단됨"),
    ("Not finished", "未完成", "未完了", "완료되지 않음"),
    ("Go confirm ›", "去确认 ›", "確認する ›", "확인하기 ›"),
    ("Retry", "重试", "再試行", "다시 시도"),
)
