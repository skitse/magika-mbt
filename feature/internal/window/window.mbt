///|
/// Python `bytes.lstrip()` / `rstrip()` 认定的空白：\t \n \v \f \r 和空格。
fn is_space(b : Byte) -> Bool {
  match b {
    b'\x09'..<=b'\x0d' | b' ' => true
    _ => false
  }
}

///|
/// 取开头、结尾两段字节，返回长度 `beg_size + end_size` 的编号：
///
/// - 前 `beg_size` 个：开头 `block_size` 字节去掉前面的空白后取前几个，不够的在后面补 `padding`。
/// - 后 `end_size` 个：结尾 `block_size` 字节去掉后面的空白后取后几个，不够的在前面补 `padding`。
///
/// 只读开头和结尾各一块，和内容多长无关。尺寸做成参数，是为了能直接跑官方的样例。
pub fn ids(
  content : BytesView,
  beg_size~ : Int32,
  end_size~ : Int32,
  block_size~ : Int32,
  padding~ : Int32,
) -> FixedArray[Int32] {
  let out = FixedArray::make(beg_size + end_size, padding)
  let length = content.length()
  let block = if length < block_size { length } else { block_size }
  let mut start = 0
  while start < block && is_space(content[start]) {
    start += 1
  }
  let head = if block - start < beg_size { block - start } else { beg_size }
  for i in 0..<head {
    out[i] = content[start + i].to_int()
  }
  let lower = length - block
  let mut stop = length
  while stop > lower && is_space(content[stop - 1]) {
    stop -= 1
  }
  let tail = if stop - lower < end_size { stop - lower } else { end_size }
  for i in 0..<tail {
    out[beg_size + end_size - tail + i] = content[stop - tail + i].to_int()
  }
  out
}
