///|
/// 只钉住几条主要规则；和官方逐项比对在 `tools/ci.d/feature.sh`。
fn ready_label(content : BytesView) -> String {
  match @feature.extract(content) {
    Ready(p) => p.output.label
    NeedsModel(_) => "(model)"
  }
}

///|
test "no model for empty or tiny content" {
  assert_true(ready_label(b"") is "empty")
  assert_true(ready_label(b"abc") is "txt")
  assert_true(ready_label(b"\xff\x00") is "unknown")
  assert_true(ready_label(b"      a      ") is "txt")
  assert_true(ready_label(b"abcdefgh") is "(model)")
}

///|
test "ids are stripped and padded" {
  guard @feature.extract(b"  abcdefgh\n") is NeedsModel(ids) else {
    fail("expected ids")
  }
  assert_true(ids.length() == 2048)
  assert_true(ids[0] == 97 && ids[7] == 104 && ids[8] == 10 && ids[9] == 256)
  assert_true(ids[2047] == 104 && ids[2038] == 32 && ids[2037] == 256)
}

///|
test "low confidence falls back to a generic type" {
  let scores = Array::make(214, (0.0 : Float))
  scores[0] = 0.4
  let p = @feature.resolve(scores)
  assert_true(p.dl.label is "3gp")
  assert_true(p.output.label is "unknown")
  assert_true(p.overwrite_reason is LowConfidence)
  let p = @feature.resolve(scores, mode=BestGuess)
  assert_true(p.output.label is "3gp")
  assert_true(p.overwrite_reason is NoOverwrite)
}

///|
test "first and last block are enough for a large file" {
  let data = Bytes::makei(20000, i => (i % 251).to_byte())
  let ends = Bytes::makei(8192, i => {
    if i < 4096 {
      data[i]
    } else {
      data[20000 - 8192 + i]
    }
  })
  guard @feature.extract(data) is NeedsModel(all) else { fail("expected ids") }
  guard @feature.extract(ends) is NeedsModel(two) else { fail("expected ids") }
  for i in 0..<all.length() {
    assert_true(all[i] == two[i])
  }
}

///|
fn view_length(tokens : ArrayView[Int32]) -> Int32 {
  tokens.length()
}

///|
/// 模型那边收 `ArrayView[Int]`，编号要能不经转换直接传过去。
test "ids can be passed as a view" {
  guard @feature.extract(b"abcdefgh") is NeedsModel(ids) else {
    fail("expected ids")
  }
  assert_true(view_length(ids) == 2048)
}
