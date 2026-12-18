@0x93375df6b1539d69;

struct Guest {
  name @0 :Text;
}

struct GuestList {
  guests @0 :List(Guest);
}
