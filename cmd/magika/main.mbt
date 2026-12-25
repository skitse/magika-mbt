///|
extern "C" fn isatty(fd : Int) -> Int = "isatty"

///|
const VERSION : String = "magika-mbt 0.1.0 standard_v3_3"

///|
fn command() -> @argparse.Command {
  let formats = ["json", "jsonl", "format"]
  @argparse.Command(
    "magika",
    about="Determines file content types using AI",
    version=VERSION,
    arg_required_else_help=true,
    flags=[
      FlagArg(
        "recursive",
        short='r',
        about="Identifies files within directories instead of identifying the directory itself",
      ),
      FlagArg(
        "no-dereference",
        about="Identifies symbolic links as is instead of following them",
      ),
      FlagArg("colors", about="Prints with colors regardless of terminal support", conflicts_with=[
        "no-colors",
      ]),
      FlagArg(
        "no-colors",
        about="Prints without colors regardless of terminal support",
      ),
      FlagArg(
        "output-score",
        short='s',
        about="Prints the prediction score in addition to the content type",
        conflicts_with=formats,
      ),
      FlagArg(
        "mime-type",
        short='i',
        about="Prints the MIME type instead of the content type description",
        conflicts_with=formats,
      ),
      FlagArg(
        "label",
        short='l',
        about="Prints a simple label instead of the content type description",
        conflicts_with=["mime-type", "json", "jsonl", "format"],
      ),
      FlagArg("json", about="Prints in JSON format", conflicts_with=[
        "jsonl", "format",
      ]),
      FlagArg("jsonl", about="Prints in JSONL format", conflicts_with=["format"]),
    ],
    options=[
      OptionArg(
        "prediction-mode",
        about="Not in the official CLI: high_confidence (default), medium_confidence or best_guess",
      ),
      OptionArg(
        "format",
        about="Prints using a custom format: %p path, %l label, %d description, %g group, %m MIME type, %e extensions, %s score, %S score in percent, %b model output if overruled, %% a literal %",
        allow_hyphen_values=true,
      ),
    ],
    positionals=[
      PositionArg(
        "path",
        about="Files to analyze. Use a dash (-) to read from standard input (only once)",
        num_args=ValueRange(lower=0),
      ),
    ],
  )
}

///|
struct Flags {
  mode : @lib.Mode
  recursive : Bool
  follow : Bool
  json : Bool
  jsonl : Bool
  template : String
  color : Bool
  truecolor : Bool
}

///|
/// 终端颜色的环境变量约定：CLICOLOR_FORCE 优先，其次 NO_COLOR，再看 CLICOLOR 和是不是终端。
fn colors_by_default() -> Bool {
  if @env.get_env_var("CLICOLOR_FORCE") is Some(v) && v != "0" {
    true
  } else if @env.get_env_var("NO_COLOR") is Some(_) {
    false
  } else {
    !(@env.get_env_var("CLICOLOR") is Some("0")) && isatty(1) != 0
  }
}

///|
/// 名字和官方 Python 包的 `PredictionMode` 一致。
fn mode_of(name : String) -> @lib.Mode? {
  match name {
    "high_confidence" => Some(HighConfidence)
    "medium_confidence" => Some(MediumConfidence)
    "best_guess" => Some(BestGuess)
    _ => None
  }
}

///|
fn flags_of(matches : @argparse.Matches, mode : @lib.Mode) -> Flags {
  let on = fn(name) { matches.flags.get(name) is Some(true) }
  let template = match matches.values.get("format") {
    Some([.., custom]) => custom
    _ =>
      @report.default_template(
        mime=on("mime-type"),
        label=on("label"),
        score=on("output-score"),
      )
  }
  {
    mode,
    recursive: on("recursive"),
    follow: !on("no-dereference"),
    json: on("json"),
    jsonl: on("jsonl"),
    template,
    color: on("colors") || (!on("no-colors") && colors_by_default()),
    truecolor: @env.get_env_var("COLORTERM") is Some("truecolor" | "24bit"),
  }
}

///|
/// 按 UTF-8 字节顺序比（等于按码点比）；`String` 自带的比较先看长度。
fn by_name(a : String, b : String) -> Int {
  let left = a.iter()
  let right = b.iter()
  while true {
    match (left.next(), right.next()) {
      (Some(x), Some(y)) =>
        if x != y {
          return x.to_int() - y.to_int()
        }
      (Some(_), None) => return 1
      (None, Some(_)) => return -1
      (None, None) => break
    }
  }
  0
}

///|
fn join(dir : String, name : String) -> String {
  if dir.has_suffix("/") {
    "\{dir}\{name}"
  } else {
    "\{dir}/\{name}"
  }
}

///|
/// 出错的话术要和官方一样带上系统的说明，取它的函数在 async 库里标着内部用；
/// 依赖版本固定在 moon.mod 里。
#warnings("-alert_internal")
fn failure(error : Error) -> @report.Outcome {
  match error {
    @os_error.OSError(errno, ..) as os => {
      let status = if os.is_ENOENT() {
        "file_does_not_exist"
      } else if os.is_EACCES() {
        "permission_error"
      } else {
        "unknown"
      }
      Failed(
        message="\{@os_error.errno_to_string(errno)} (os error \{errno})",
        status~,
      )
    }
    other => Failed(message="\{other}", status="unknown")
  }
}

///|
/// 看一个路径。要递归的目录把里面的条目放进 `todo`，自己不产生结果。
async fn inspect_path(
  flags : Flags,
  todo : Array[String],
  path : String,
) -> @report.Outcome? {
  if path == "-" {
    return Some(Content(@lib.identify(read_stdin_ends(), mode=flags.mode)))
  }
  match @fs.kind(path, follow_symlink=flags.follow) {
    Directory =>
      if flags.recursive {
        let names = @fs.readdir(path, include_hidden=true)
        names.sort_by(by_name)
        // `todo` 从末尾取，倒着放
        for i = names.length() - 1; i >= 0; i = i - 1 {
          todo.push(join(path, names[i]))
        }
        None
      } else {
        Some(Inode(@feature.directory_type))
      }
    SymLink => Some(Inode(@feature.symlink_type))
    Regular => Some(Content(@lib.identify(read_ends(path), mode=flags.mode)))
    // 管道、设备、套接字的大小是 0，官方报空文件。这里不打开它们，免得一直等
    _ => Some(Content(@lib.identify(b"")))
  }
}

///|
async fn run(flags : Flags, paths : Array[String]) -> Bool {
  let todo = paths.rev()
  let undefined = @lib.identify(b"").dl
  let mut failed = false
  let mut printed = false
  if flags.json {
    @stdio.stdout.write("[")
  }
  while todo.pop() is Some(path) {
    let outcome = inspect_path(flags, todo, path) catch {
      error => Some(failure(error))
    }
    guard outcome is Some(outcome) else { continue }
    failed = failed || outcome is Failed(..)
    let chunk = if flags.json {
      let entry = @report.json(path, outcome, undefined~, indent=2)
      let separator = if printed { "," } else { "" }
      "\{separator}\n  \{entry.replace_all(old="\n", new="\n  ")}"
    } else if flags.jsonl {
      "\{@report.json(path, outcome, undefined~, indent=0)}\n"
    } else {
      let line = @report.text(path, outcome, flags.template)
      if flags.color {
        "\{@report.paint(line, outcome, truecolor=flags.truecolor)}\n"
      } else {
        "\{line}\n"
      }
    }
    @stdio.stdout.write(chunk)
    printed = true
  }
  if flags.json {
    @stdio.stdout.write(if printed { "\n]\n" } else { "]\n" })
  }
  failed
}

///|
async fn usage_error(message : String) -> Unit {
  @stdio.stderr.write("\{message}\n")
  @env.exit(2)
}

///|
async fn main {
  let argv = @env.args()
  let argv = if argv.is_empty() { [] } else { argv[1:].to_owned() }
  let matches = match @argparse.parse_outcome(command(), argv~) {
    Parsed(matches) => matches
    Help(text) => {
      @stdio.stdout.write("\{text}\n")
      // 什么参数都没给时算用法错误
      @env.exit(if argv.is_empty() { 2 } else { 0 })
    }
    Version(text) => {
      @stdio.stdout.write("\{text}\n")
      @env.exit(0)
    }
    Failed(error) => {
      usage_error("\{error}")
      @env.exit(2)
    }
  }
  let paths = matches.values.get("path").unwrap_or([])
  if paths.filter(p => p == "-").length() > 1 {
    @stdio.stderr.write("Error: only one path can be the standard input\n")
    @env.exit(1)
  }
  let mode = match matches.values.get("prediction-mode") {
    Some([.., name]) =>
      match mode_of(name) {
        Some(mode) => mode
        None => {
          usage_error("error: invalid value '\{name}' for '--prediction-mode'")
          @env.exit(2)
        }
      }
    _ => HighConfidence
  }
  // 读端提前关掉（比如接了 head）不算错
  let failed = run(flags_of(matches, mode), paths) catch {
    @os_error.OSError(errno, ..) if errno == 32 => false
    error => raise error
  }
  if failed {
    @env.exit(1)
  }
}
