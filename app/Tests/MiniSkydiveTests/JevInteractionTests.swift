import Foundation
import Testing
@testable import MiniSkydiveKit

@Suite("Jev 只读语音记录")
struct JevInteractionTests {
    private func decision(_ id: Int, mode: String = "enforce", outcome: String = "started") throws -> JevInteraction.Event {
        let data: [String: Any] = [
            "utterance_id": id, "mode": mode, "outcome": outcome,
            "relation": "new_task", "route": "vision", "reason": "vision",
            "confidence": 0.912, "elapsed_ms": 152.5, "asr_ms": 81,
        ]
        return try #require(JevInteraction.Event(type: "interaction.decision", data: data))
    }

    private func metrics(_ id: Int, _ requests: Int, _ images: Int) throws -> JevInteraction.Event {
        try #require(JevInteraction.Event(type: "interaction.metrics", data: [
            "utterance_id": id, "requests": requests, "images": images,
        ]))
    }

    @Test("影子与观察结果只列候选，视觉路径不是外发统计")
    func candidateOnly() throws {
        var state = JevInteraction()
        for (mode, outcome) in [("shadow", "observed"), ("shadow", "paused"), ("enforce", "observed")] {
            state.receive(try decision(1, mode: mode, outcome: outcome))
            let latest = try #require(state.decision)
            #expect(latest.summary.contains("仅候选"))
            #expect(latest.relation == "新任务")
            #expect(latest.route == "需要画面")
            #expect(latest.confidence == 0.912)
            #expect(latest.asrMS == 81)
            #expect(latest.elapsedMS == 152.5)
            #expect(state.metrics == nil)
        }
    }

    @Test("按轮次归并累计值，区分零、未上报和迟到事件")
    func cumulativeCounts() throws {
        var state = JevInteraction()
        state.receive(try decision(1))
        state.receive(try metrics(1, 0, 0))
        #expect(state.metrics?.requests == 0)
        state.receive(try metrics(1, 2, 3))
        state.receive(try metrics(1, 2, 3))
        state.receive(try metrics(1, 1, 1))
        state.receive(try metrics(2, 4, 0))
        state.receive(try metrics(2, 1, 0))
        #expect(state.metrics?.requests == 2)
        #expect(state.metrics?.images == 3)
        state.receive(try decision(2))
        #expect(state.metrics?.requests == 4)
        #expect(state.metrics?.images == 0)
        state.receive(try decision(3))
        state.receive(try metrics(1, 5, 6))
        state.receive(try decision(2, outcome: "paused"))
        #expect(state.metrics == nil)
        #expect(state.decision?.utteranceID == 3)
        #expect(state.decision?.summary == "已启动任务")
    }

    @Test("冻结仅作为记录，下一轮语音直接更新结果")
    func nextUtteranceReplacesPause() throws {
        var state = JevInteraction()
        state.receive(try decision(4, outcome: "paused"))
        state.receive(try metrics(4, 1, 0))
        #expect(state.decision?.outcome == .paused)
        #expect(state.metrics?.requests == 1)
        state.receive(try decision(5, outcome: "updated"))
        #expect(state.decision?.outcome == .updated)
        #expect(state.metrics == nil)
    }

    @Test("忽略旧版手动恢复回执，不覆盖当前记录")
    func rejectsLegacyResume() throws {
        var state = JevInteraction()
        state.receive(try decision(5, outcome: "ignored"))
        let data: [String: Any] = ["utterance_id": 5, "mode": "enforce", "outcome": "resumed"]
        #expect(JevInteraction.Event(type: "interaction.decision", data: data) == nil)
        #expect(state.decision?.outcome == .ignored)
    }

    @Test("未知字符串、转写和错误数字不进入面板")
    func privacyAndValidation() throws {
        let json = """
        {"utterance_id":0,"mode":"enforce","outcome":"failed","relation":"private",
         "route":"private","reason":"private","transcript":"private","confidence":2,
         "elapsed_ms":-1,"asr_ms":true}
        """
        let data = try #require(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        var state = JevInteraction()
        state.receive(try #require(JevInteraction.Event(type: "interaction.decision", data: data)))
        let latest = try #require(state.decision)
        #expect(!String(reflecting: latest).contains("private"))
        #expect(latest.confidence == nil)
        #expect(latest.elapsedMS == nil)
        #expect(latest.asrMS == nil)
        for invalid in [true, -1, 0.5, "3"] as [Any] {
            let fields: [String: Any] = ["utterance_id": 1, "requests": invalid, "images": 0]
            #expect(JevInteraction.Event(type: "interaction.metrics", data: fields) == nil)
        }
        #expect(JevInteraction.Event(type: "interaction.metrics", data: ["utterance_id": 1]) == nil)
        #expect(JevInteraction.Event(type: "interaction.decision", data: ["outcome": "paused"]) == nil)
    }
}
