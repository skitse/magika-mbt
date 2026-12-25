///|
/// `moon run --release examples/identify`：识别几段内置的内容。
fn main {
  let samples : Array[(String, Bytes)] = [
    (
      "python",
      @utf8.encode(
        "import os\nimport sys\n\ndef main():\n    for name in os.listdir(sys.argv[1]):\n        print(name)\n",
      ),
    ),
    (
      "json",
      @utf8.encode(
        "{\"name\": \"demo\", \"version\": \"1.0.0\", \"tags\": [\"a\", \"b\"], \"private\": true}\n",
      ),
    ),
    (
      "shell",
      @utf8.encode(
        "#!/bin/sh\nset -e\nfor f in *.log; do\n  gzip \"$f\"\ndone\necho done\n",
      ),
    ),
    ("png header", b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x00\x01"),
    ("empty", b""),
  ]
  for sample in samples {
    let (name, content) = sample
    let result = @magika.identify(content)
    println(
      "\{name}: \{result.output.label}, \{result.output.description}, score \{result.score}",
    )
  }
}
