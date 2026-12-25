import Foundation

/// Ephemeral, display-safe metadata for the latest utterance in one Jev session.
public struct JevInteraction: Sendable {
    public struct Decision: Sendable {
        public enum Mode: String, Sendable { case shadow, enforce }
        public enum Outcome: String, Sendable {
            case ignored, updated, cancelled, started, paused, observed, failed
        }

        public let utteranceID: Int
        public let mode: Mode
        public let outcome: Outcome
        public let relation: String
        public let route: String
        public let reason: String
        public let confidence: Double?
        public let elapsedMS: Double?
        public let asrMS: Double?

        public var summary: String {
            if mode == .shadow { return "影子模式 · 仅候选" }
            switch outcome {
            case .observed: return "仅候选"
            case .ignored: return "已忽略"
            case .updated: return "已更新原任务"
            case .cancelled: return "已取消"
            case .started: return "已启动任务"
            case .paused: return "本轮已冻结待执行操作"
            case .failed: return "处理失败"
            }
        }

        // Never retain arbitrary server text (including unexpected reason strings).
        fileprivate init?(id: Int, data: [String: Any]) {
            guard let mode = Mode(rawValue: data["mode"] as? String ?? ""),
                  let outcome = Outcome(rawValue: data["outcome"] as? String ?? "") else { return nil }
            utteranceID = id
            self.mode = mode
            self.outcome = outcome
            relation = [
                "ignore": "无关", "continue": "补充", "correct": "纠正",
                "cancel": "取消", "new_task": "新任务", "uncertain": "不确定",
            ][data["relation"] as? String ?? ""] ?? "未知关系"
            let routes = [
                "vision": "需要画面", "text": "纯文字", "browser": "本机打开浏览器",
                "pageup": "本机上翻", "pagedown": "本机下翻", "clear": "本机清除标注",
                "clock": "本机查时间", "date": "本机查日期", "none": "无路径",
            ]
            route = routes[data["route"] as? String ?? ""] ?? "未知路径"
            let code = data["reason"] as? String ?? ""
            reason = [
                "ignore": "无需回应", "continue": "补充原任务", "correct": "纠正原任务",
                "cancel": "请求停止", "new_task": "独立请求", "veto": "未通过执行检查",
                "low_confidence": "得分偏低", "uncertain": "意图不明确", "incomplete": "语句未完",
                "timeout": "判断超时", "unavailable": "模型不可用", "invalid_response": "模型响应无效",
                "invalid_input": "输入无效", "TimeoutError": "判断超时",
                "state_changed": "任务或窗口已变化", "resume_check": "未恢复旧操作",
                "no_stable_goal": "缺少可更新的任务", "browser_disabled": "本机浏览器操作未启用",
                "awaiting_receipt": "正在等待操作回执",
                "stop_unconfirmed": "未确认是直接停止指令", "blocked": "语义复核未通过",
                "browser_veto": "未确认是单独打开浏览器", "lookup": "需要查询页面",
                "ambiguous_relation": "与当前任务的关系不明确",
            ][code] ?? routes[code].map { "候选：\($0)" } ?? "原因未识别"
            confidence = number(data["confidence"]).flatMap { $0.doubleValue <= 1 ? $0.doubleValue : nil }
            elapsedMS = number(data["elapsed_ms"])?.doubleValue
            asrMS = number(data["asr_ms"])?.doubleValue
        }
    }

    public struct Metrics: Sendable {
        public let utteranceID: Int
        public let requests: Int
        public let images: Int

        fileprivate func supersedes(_ previous: Metrics?) -> Bool {
            guard let previous else { return true }
            if utteranceID != previous.utteranceID { return utteranceID > previous.utteranceID }
            return requests >= previous.requests && images >= previous.images
        }
    }

    public enum Event: Sendable {
        case decision(Decision)
        case metrics(Metrics)

        init?(type: String, data: [String: Any]) {
            guard let id = integer(data["utterance_id"]) else { return nil }
            switch type {
            case "interaction.decision":
                guard let decision = Decision(id: id, data: data) else { return nil }
                self = .decision(decision)
            case "interaction.metrics":
                guard let requests = integer(data["requests"]), let images = integer(data["images"]) else { return nil }
                self = .metrics(Metrics(utteranceID: id, requests: requests, images: images))
            default:
                return nil
            }
        }
    }

    public private(set) var decision: Decision?
    public private(set) var metrics: Metrics?
    private var earlyMetrics: Metrics?

    public init() {}

    public mutating func receive(_ event: Event) {
        switch event {
        case .decision(let next):
            guard next.utteranceID >= (decision?.utteranceID ?? 0) else { return }
            if next.utteranceID != decision?.utteranceID {
                metrics = earlyMetrics?.utteranceID == next.utteranceID ? earlyMetrics : nil
                if let earlyMetrics, earlyMetrics.utteranceID <= next.utteranceID { self.earlyMetrics = nil }
            }
            decision = next
        case .metrics(let next):
            // Counts are cumulative snapshots, not deltas. Never infer them from the route.
            guard next.utteranceID >= (decision?.utteranceID ?? 0) else { return }
            if next.utteranceID == decision?.utteranceID {
                if next.supersedes(metrics) { metrics = next }
            } else if next.supersedes(earlyMetrics) {
                earlyMetrics = next
            }
        }
    }

    private static func number(_ value: Any?) -> NSNumber? {
        guard let n = value as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(),
              n.doubleValue.isFinite, n.doubleValue >= 0 else { return nil }
        return n
    }

    private static func integer(_ value: Any?) -> Int? {
        number(value).flatMap { Int(exactly: $0) }
    }
}
