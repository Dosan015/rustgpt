//! RFC 4180 CSV: comma-separated, `"`-quoted fields that may contain commas,
//! newlines and doubled quotes (`""`). Both `\n` and `\r\n` end a record.

/// Parses CSV text into records of fields. Returns `(line, message)` on error.
///
/// # Errors
/// An unterminated quoted field, or a stray character after a closing quote.
pub fn parse(text: &str) -> std::result::Result<Vec<Vec<String>>, (usize, String)> {
    let mut records = Vec::new();
    let mut record = Vec::new();
    let mut field = String::new();
    let mut chars = text.chars().peekable();
    let mut line = 1;
    let mut at_field_start = true;
    let mut row_has_data = false;
    while let Some(c) = chars.next() {
        match c {
            '"' if at_field_start => {
                let quote_line = line;
                loop {
                    match chars.next() {
                        None => return Err((quote_line, "unterminated quoted field".into())),
                        Some('"') if chars.peek() == Some(&'"') => {
                            chars.next();
                            field.push('"');
                        }
                        Some('"') => break,
                        Some(ch) => {
                            if ch == '\n' {
                                line += 1;
                            }
                            field.push(ch);
                        }
                    }
                }
                match chars.peek() {
                    None | Some(',' | '\n' | '\r') => {}
                    Some(ch) => return Err((line, format!("unexpected {ch:?} after closing quote"))),
                }
                at_field_start = false;
                row_has_data = true;
            }
            ',' => {
                record.push(std::mem::take(&mut field));
                at_field_start = true;
                row_has_data = true;
            }
            '\r' if chars.peek() == Some(&'\n') => {}
            '\n' => {
                if row_has_data || !field.is_empty() {
                    record.push(std::mem::take(&mut field));
                    records.push(std::mem::take(&mut record));
                }
                line += 1;
                at_field_start = true;
                row_has_data = false;
            }
            c => {
                field.push(c);
                at_field_start = false;
                row_has_data = true;
            }
        }
    }
    if row_has_data || !field.is_empty() {
        record.push(field);
        records.push(record);
    }
    Ok(records)
}
