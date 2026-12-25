///|
/// 模型只看开头和结尾各一块，两块加起来是最多要读的字节数。
const BLOCK : Int = 4096

///|
/// 从 `position` 起读满 `len` 字节；文件中途变短就少给。
async fn read_block(file : @fs.File, position : Int64, len : Int) -> Bytes {
  let buf : FixedArray[Byte] = FixedArray::make(len, 0)
  let mut done = 0
  while done < len {
    let n = file.read_at(
      buf,
      position=position + done.to_int64(),
      offset=done,
      len=len - done,
    )
    if n == 0 {
      break
    }
    done += n
  }
  Bytes::from_array(Array::makei(done, i => buf[i]))
}

///|
/// 普通文件里模型要看的部分。多大的文件都只读这么多。
async fn read_ends(path : String) -> Bytes {
  let file = @fs.open(path, mode=ReadOnly)
  defer file.close()
  let size = file.size()
  if size <= (2 * BLOCK).to_int64() {
    read_block(file, 0, size.to_int())
  } else {
    let out = @buffer.new()
    out.write_bytes(read_block(file, 0, BLOCK))
    out.write_bytes(read_block(file, size - BLOCK.to_int64(), BLOCK))
    out.to_bytes()
  }
}

///|
/// 标准输入长度未知：边读边丢掉中间，内存不随输入变大。
async fn read_stdin_ends() -> Bytes {
  let mut kept = @buffer.new()
  while @stdio.stdin.read_some(max_len=65536) is Some(chunk) {
    kept.write_bytes(chunk)
    if kept.length() > 2 * BLOCK {
      let all = kept.to_bytes()
      kept = @buffer.new()
      kept.write_bytes(all[:BLOCK].to_owned())
      kept.write_bytes(all[all.length() - BLOCK:].to_owned())
    }
  }
  kept.to_bytes()
}
