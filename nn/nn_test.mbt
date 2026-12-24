///|
test "predict returns a probability per class" {
  let model = @nn.Model::load()
  let tokens = Array::makei(@nn.INPUT_LEN, i => i % 257)
  let p = model.predict(tokens)
  assert_eq(p.length(), @nn.CLASS_COUNT)
  let mut total : Float = 0.0
  for v in p {
    assert_true(v >= 0.0 && v <= 1.0)
    total += v
  }
  assert_true(total > 0.999 && total < 1.001)
}
