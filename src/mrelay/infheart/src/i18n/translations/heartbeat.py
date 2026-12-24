"""心跳监测 (whether each piece of a running task still answers) in the four-language catalogs.

Rows: (English, Simplified Chinese, Japanese, Korean); the Chinese is the source. ``MESSAGES`` are the lanes' notes the
backends write (``studio/agent/visibility/heartbeat.py``), the words and answers the tracker card and the task bar draw,
and the chat's notice of a "stalled" pause, registered only in ``CONTEXT``. ``STUDIO`` rows are model errors the chat
renders by their message id, registered in the Studio context.
"""

CONTEXT = "InfHeartOSHeartbeat"

MESSAGES = (
    # A lane's state (the dot's hover).
    ("Normal", "正常", "正常", "정상"),
    ("Slow", "较慢", "遅延中", "느림"),
    ("Not responding", "没响应", "応答なし", "응답 없음"),
    ("Quiet for {seconds} s", "{seconds} 秒没动静", "{seconds} 秒間反応なし", "{seconds}초 동안 반응 없음"),
    # What a lane watches.
    ("Model reply", "模型回复", "モデルの返信", "모델 응답"),
    ("Background Blender", "后台 Blender", "バックグラウンド Blender", "백그라운드 Blender"),
    ("Cloud generation", "云端生成", "クラウド生成", "클라우드 생성"),
    ("Hero", "英雄", "ヒーロー", "영웅"),
    # The answers on a lane that does not respond.
    ("Wait longer", "再等等", "もう少し待つ", "조금 더 기다리기"),
    ("Skip this step", "跳过这一步", "このステップをスキップ", "이 단계 건너뛰기"),
    ("End task", "结束任务", "タスクを終了", "작업 종료"),
    # Notes the backends write on a lane.
    ("No reply for {seconds} s, retrying", "{seconds} 秒没回复，正在重试", "{seconds} 秒間返信がないため再試行中",
     "{seconds}초 동안 응답이 없어 다시 시도하는 중"),
    ("No reply for {seconds} s after a retry, paused", "重试后仍 {seconds} 秒没回复，已暂停",
     "再試行後も {seconds} 秒間返信がないため一時停止しました", "다시 시도한 뒤에도 {seconds}초 동안 응답이 없어 일시 중지했습니다"),
    ("Background Blender stopped answering; restarted it", "后台 Blender 没响应，已换新进程重试",
     "バックグラウンド Blender が応答しないため、新しいプロセスで再試行しました",
     "백그라운드 Blender가 응답하지 않아 새 프로세스로 다시 시도했습니다"),
    ("Background Blender is busy in a long step", "后台 Blender 正在执行耗时步骤",
     "バックグラウンド Blender は時間のかかる処理を実行中です", "백그라운드 Blender가 오래 걸리는 단계를 실행 중입니다"),
    ("No change for {minutes} min", "{minutes} 分钟没有变化", "{minutes} 分間変化がありません", "{minutes}분 동안 변화 없음"),
    ("No action for {seconds} s; the lead takes over", "{seconds} 秒没有动作，队长接手",
     "{seconds} 秒間動きがないため、リーダーが引き継ぎます", "{seconds}초 동안 움직임이 없어 리더가 이어받습니다"),
    ("Skipped", "已跳过", "スキップしました", "건너뜀"),
    # The chat's notice of a task paused because the model stopped replying (CheckpointBlock reason "stalled").
    ("The model stopped replying, and again after a retry, so the task paused. It is not finished; continuing tries "
     "again.", "模型停止回复，重试后仍没回复，任务已暂停。任务还没完成，继续即可重试。",
     "モデルの返信が止まり、再試行しても返信がないため、タスクを一時停止しました。タスクは未完了です。続行すると再試行します。",
     "모델 응답이 멈췄고 다시 시도해도 응답이 없어 작업을 일시 중지했습니다. 작업은 아직 완료되지 않았습니다. 계속하면 다시 시도합니다."),
)

STUDIO = (
    # model_services/requests.py STREAM_STALL_MESSAGE: a reply that began and then went quiet.
    ("The model stopped replying for {seconds} seconds.", "模型已 {seconds} 秒没有继续回复。",
     "モデルの返信が {seconds} 秒間止まっています。", "모델 응답이 {seconds}초 동안 멈췄습니다."),
)
