"""The task ceremony (接任务 banner, 结算 page and chat card) and its settings in the four-language catalogs.

Rows: (English, Simplified Chinese, Japanese, Korean). ``MESSAGES`` are drawn by ``component/ceremony_overlay.py``
and ``agent/ui/settlement_card.py`` and registered only in ``CONTEXT``: short words such as "Works", "Time" or "Steps" read differently elsewhere in the
Studio. ``SETTINGS`` are the settings rows, the preference names and their choices, registered in the Studio and
preference contexts.
"""

CONTEXT = "InfHeartOSCeremony"

MESSAGES = (
    # The ribbons.
    ("New task", "新任务", "新しいタスク", "새 임무"),
    ("Task complete", "任务完成", "タスク完了", "임무 완료"),
    ("Task interrupted", "任务中断", "タスク中断", "임무 중단"),
    ("Task", "任务", "タスク", "임무"),
    # The start banner's line: what kind of run, how many heroes, how long it may take.
    ("Demo", "演示", "デモ", "데모"),
    ("Agent", "Agent", "エージェント", "에이전트"),
    ("{count} heroes", "{count} 位英雄", "ヒーロー {count} 人", "영웅 {count}명"),
    ("About {seconds} s", "预计 {seconds} 秒", "約 {seconds} 秒", "약 {seconds}초"),
    ("About {minutes} min", "预计 {minutes} 分钟", "約 {minutes} 分", "약 {minutes}분"),
    ("About {low}–{high} min", "预计 {low}–{high} 分钟", "約 {low}–{high} 分", "약 {low}–{high}분"),
    # The finish banner's stats.
    ("Works", "件作品", "作品", "작품"),
    ("Time", "用时", "所要時間", "소요 시간"),
    ("Stopped before any change", "还没开始改动", "変更前に停止", "변경 전에 멈춤"),
    ("Frame {name}", "聚焦 {name}", "{name} にフォーカス", "{name}에 초점"),
    # The settlement page (结算).
    # The follow-ups.
    ("Back to my view", "回到原视角", "元の視点に戻る", "원래 시점으로"),
    ("Return to the view from before the run", "回到这轮开始前的视角", "実行前の視点に戻ります", "실행 전 시점으로 돌아갑니다"),
    ("Replay", "回放", "リプレイ", "다시 보기"),
    ("Play this task back step by step", "一步步回放这轮任务", "このタスクを一歩ずつ再生します", "이번 임무를 단계별로 다시 봅니다"),
    ("Save replay", "保存回放", "リプレイを保存", "다시 보기 저장"),
    ("Saving replay…", "回放保存中…", "リプレイを保存中…", "다시 보기 저장 중…"),
    ("Saving replay {percent}%", "回放保存中 {percent}%", "リプレイを保存中 {percent}%", "다시 보기 저장 중 {percent}%"),
    ("Show video", "查看视频", "動画を表示", "영상 보기"),
    # The finish window's film strip: its first frame plays the replay, its last saves it as a video.
    ("Watch replay", "看回放", "リプレイを見る", "다시 보기 재생"),
    ("Save as video", "存成视频", "動画として保存", "영상으로 저장"),
    ("Play the saved replay", "播放保存好的回放", "保存したリプレイを再生します", "저장한 다시 보기를 재생합니다"),
    ("Make a video from the replay", "把回放保存成视频", "リプレイから映像を作ります", "다시 보기로 영상을 만듭니다"),
    ("Finish the rest", "继续完成", "続きを完了", "이어서 완료"),
    ("The Agent finishes the unfinished objectives", "让 Agent 接着做完没完成的目标", "エージェントが未完了の目標を仕上げます",
     "에이전트가 남은 목표를 마저 끝냅니다"),
    ("Finish the remaining tasks", "继续完成剩下的任务", "残りのタスクを続けて完了してください", "남은 임무를 이어서 끝내 주세요"),
    ("Cannot continue right now", "现在无法继续", "今は続行できません", "지금은 이어갈 수 없습니다"),
    ("Close", "关闭", "閉じる", "닫기"),
    ("Keep", "保持", "保持", "유지"),
    ("Kept open", "已保持", "保持中", "유지 중"),
    ("Resume", "恢复", "再開", "재개"),
    ("Keep this window open", "保持打开，不自动关闭", "自動で閉じずに開いたままにする", "자동으로 닫지 않고 열어 두기"),
    ("Close by itself again", "恢复自动关闭", "自動で閉じるように戻す", "다시 자동으로 닫기"),
    ("Drag to move", "拖动以移动", "ドラッグして移動", "드래그하여 이동"),
    # Why a task stopped (the finish page, the tracker and the chat card).
    ("You stopped the task", "你停止了任务", "タスクを停止しました", "임무를 멈췄습니다"),
    ("Account balance ran out", "账户余额不足", "アカウントの残高が不足しています", "계정 잔액이 부족합니다"),
    ("Sign-in expired", "登录已失效", "ログインの有効期限が切れました", "로그인이 만료되었습니다"),
    ("The service is busy", "服务繁忙", "サービスが混み合っています", "서비스가 혼잡합니다"),
    ("Another file was opened", "打开了另一个文件", "別のファイルを開きました", "다른 파일을 열었습니다"),
    ("Blender closed during the task", "任务进行中 Blender 退出了", "タスク中に Blender が終了しました",
     "임무 중에 Blender가 종료되었습니다"),
    ("The final check did not pass", "验收没过", "最終チェックに通りませんでした", "최종 검수를 통과하지 못했습니다"),
    ("A step stopped responding", "有一步没响应", "応答しなくなったステップがあります", "응답하지 않는 단계가 있습니다"),
    ("An error stopped it", "出错停止", "エラーで停止しました", "오류로 멈췄습니다"),
    ("The turn ended with work left", "这一轮结束时还有目标没完成", "未完了の作業を残して終了しました",
     "남은 작업이 있는 채로 끝났습니다"),
    ("Stopped at “{name}”", "停在「{name}」", "「{name}」で停止", "「{name}」에서 멈춤"),
    ("Genesis CP ran out · the task goes on after you exchange", "Genesis CP 不足 · 兑换后自动继续",
     "Genesis CP が不足しています · 交換後に自動で続行", "Genesis CP 부족 · 교환하면 자동으로 계속"),
    ("Your API service ran out of balance", "你的 API 服务余额不足", "API サービスの残高が不足しています",
     "API 서비스 잔액이 부족합니다"),
    ("Exchange Genesis CP in the account page; the task goes on by itself", "去账户页兑换 Genesis CP，兑换后任务自动继续",
     "アカウントページで Genesis CP を交換します。交換後タスクは自動で続行します",
     "계정 페이지에서 Genesis CP를 교환합니다. 교환하면 작업이 자동으로 계속됩니다"),
    ("Check your API service; the task goes on by itself", "检查你的 API 服务，恢复后任务自动继续",
     "API サービスを確認します。復旧後タスクは自動で続行します", "API 서비스를 확인합니다. 복구되면 작업이 자동으로 계속됩니다"),
    ("Check again", "重新验收", "もう一度チェック", "다시 검수"),
    ("The Agent checks the result once more", "让 Agent 再验收一次结果", "エージェントが結果をもう一度チェックします",
     "에이전트가 결과를 한 번 더 검수합니다"),
    ("Check the result again", "重新验收一下结果", "結果をもう一度チェックしてください", "결과를 다시 검수해 주세요"),
    # The Simple level's pill and the chat card.
    ("View results", "查看结算", "結果を見る", "결산 보기"),
    ("{done}/{total} objectives", "{done}/{total} 目标", "目標 {done}/{total}", "목표 {done}/{total}"),
    ("{count} works", "{count} 件作品", "作品 {count} 点", "작품 {count}개"),
    ("MVP {name}", "MVP {name}", "MVP {name}", "MVP {name}"),
    # The start card: what is to make.
    ("To make: {names}", "要做：{names}", "作るもの：{names}", "만들 것: {names}"),
    # The finish window: its three numbers and the count before it closes by itself.
    ("Goals", "目标", "目標", "목표"),
    ("{seconds} s", "{seconds} 秒", "{seconds} 秒", "{seconds}초"),
    # The chat's result card.
    ("Complete", "完成", "完了", "완료"),
    ("{count} pieces", "{count} 件", "{count} 点", "{count}개"),
    ("Show the results again", "再看一次结算", "結果をもう一度見る", "결산 다시 보기"),
    # The interrupted window (时间线): the word in the reason's colour, what is left, the retry.
    ("{count} left", "还差 {count} 项", "残り {count} 件", "{count}개 남음"),
    ("Out of CP", "CP 不足", "CP 不足", "CP 부족"),
    ("Out of balance", "余额不足", "残高不足", "잔액 부족"),
    ("Left: {items}", "剩 {items}", "残り：{items}", "남은 항목: {items}"),
    (", ", "、", "、", ", "),
    ("Retry", "重试", "再試行", "다시 시도"),
    # An external agent ended with its plan unchecked: the user counts the rest as done.
    ("Mark all done", "都算完成", "すべて完了にする", "모두 완료로 표시"),
    ("Count the unconfirmed items as done", "把未确认的项都记为完成", "未確認の項目を完了として扱う",
     "미확인 항목을 완료로 처리"),
)

SETTINGS = (
    ("Task ceremony", "仪式感", "タスクの演出", "임무 연출"),
    ("Start banner, tracker and results", "接任务横幅、追踪卡和结算", "開始バナー・トラッカー・結果",
     "시작 배너, 추적 카드, 결산"),
    ("Demo ceremony", "演示仪式感", "デモの演出", "데모 연출"),
    ("Level for demo runs", "演示任务的档位", "デモ実行のレベル", "데모 실행 단계"),
    ("Agent ceremony", "普通 Agent 仪式感", "エージェントの演出", "에이전트 연출"),
    ("Level for Agent runs outside a demo", "非演示 Agent 任务的档位", "デモ以外のエージェント実行のレベル",
     "데모가 아닌 에이전트 실행 단계"),
    ("Simple", "简洁", "シンプル", "간결"),
    ("Full", "完整", "フル", "전체"),
    ("Only the chat card", "只留对话里的结算卡", "チャットの結果カードのみ", "대화의 결산 카드만"),
    ("Results wait in a pill, no pop-up", "结算收在顶部胶囊，不自动弹出", "結果は上部のピルに、自動表示なし",
     "결산은 상단 알약에, 자동 표시 없음"),
    ("Start banner, results open by themselves", "接任务横幅，结算页自动弹出", "開始バナーあり、結果を自動表示",
     "시작 배너, 결산 자동 표시"),
)
