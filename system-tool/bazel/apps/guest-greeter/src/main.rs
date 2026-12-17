use std::io;

use capnp::message::ReaderOptions;
use guest_schema::guest_capnp::guest_list;

fn welcome(name: &str) -> String {
    format!("Welcome {name}!")
}

/// Usage: guest-list <name>... | guest-greeter
fn main() -> capnp::Result<()> {
    let message = capnp::serialize::read_message(io::stdin().lock(), ReaderOptions::new())?;
    for guest in message.get_root::<guest_list::Reader>()?.get_guests()? {
        println!("{}", welcome(guest.get_name()?.to_str()?));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn welcome() {
        assert_eq!(super::welcome("Alice"), "Welcome Alice!");
    }
}
