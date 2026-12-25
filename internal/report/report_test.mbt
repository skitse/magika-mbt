///|
/// 和官方命令行逐项比对在 `tools/ci.d/cli.sh`，这里只钉住几条容易错的。
fn missing() -> @report.Outcome {
  Failed(
    message="No such file or directory (os error 2)",
    status="file_does_not_exist",
  )
}

///|
test "placeholders" {
  let line = @report.text("x", missing(), "%p|%l|%s|%S|%e|%%|%q|%")
  assert_true(line == "x|error|1.00|100%|[]|%|q|")
}

///|
test "error line" {
  let template = @report.default_template(mime=false, label=false, score=false)
  let line = @report.text("x", missing(), template)
  assert_true(line == "x: No such file or directory (os error 2) (error)")
}
