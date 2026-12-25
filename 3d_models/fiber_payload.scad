// SWARM fiber-following payload shell
// Units: mm

$fn = 48;

payload_w = 52;
payload_d = 42;
payload_h = 18;

module rounded_box(size, r) {
    hull() {
        for (x = [-size[0]/2+r, size[0]/2-r])
            for (y = [-size[1]/2+r, size[1]/2-r])
                translate([x,y,0]) cylinder(h=size[2], r=r);
    }
}

difference() {
    rounded_box([payload_w,payload_d,payload_h], 5);

    // Camera/IR sensor window
    translate([0,-payload_d/2-0.1,10])
        cube([18,8,8], center=true);

    // Fiber guide slot
    translate([payload_w/2+0.1,0,9])
        rotate([90,0,90])
        cylinder(h=8,r=1.8,center=true);

    // Mounting slots for drone frame
    for (x=[-18,18])
        for (y=[-13,13])
            translate([x,y,-0.1]) cylinder(h=3,r=1.7);
}
