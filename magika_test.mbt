///|
test "identify source code" {
  let code =
    #|import os
    #|import sys
    #|
    #|def main():
    #|    for name in sorted(os.listdir(sys.argv[1])):
    #|        print(name)
    #|
    #|if __name__ == "__main__":
    #|    main()
  let result = @magika.identify(@utf8.encode(code))
  assert_true(result.output.label is "python")
  assert_true(result.output.group is "code")
  assert_true(result.score > 0.9)
}

///|
test "identify without running the model" {
  assert_true(@magika.identify(b"").output.label is "empty")
  assert_true(@magika.identify(b"abc").output.label is "txt")
  assert_true(@magika.identify(b"\xff\x00").dl.label is "undefined")
}
