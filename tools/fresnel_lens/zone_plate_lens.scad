/*
 * 60 GHz Fresnel zone plate lens for HLK-LD6002 / Seeed MR60BHA1
 * with a conical baffle and a pocket for the radar module.
 *
 * Physics:
 *   zone radii:      r_n = sqrt(n * lambda * F + (n * lambda / 2)^2)
 *   phase groove:    d   = lambda / (2 * (sqrt(er) - 1))
 *   lambda = 5.0 mm @ 60 GHz
 *
 * Materials (natural, unpigmented filament, 100% infill):
 *   PP   er ~ 2.25  -> d = 5.00 mm
 *   PETG er ~ 2.60  -> d = 4.08 mm
 *   HIPS er ~ 2.50  -> d = 4.30 mm
 *
 * Print orientation for `part = "lens"` or `"all"`:
 *   flat (target) face on the build plate, grooves and baffle upward.
 *   No supports are required: grooves are open upward, the baffle narrows
 *   upward and the module pocket is open at the top.
 *
 * CLI examples:
 *   openscad -o lens.stl -D 'material="PETG"' -D 'part="lens"' zone_plate_lens.scad
 *   openscad -o baffle.stl -D 'part="baffle"' zone_plate_lens.scad
 *   openscad -o assembly.stl -D 'part="all"' zone_plate_lens.scad
 *
 * For reliable results use generate_zone_plate.py, which computes the exact
 * table and writes a self-contained .scad with the chosen parameters.
 */

/* ---------------- user parameters ---------------- */
material = "PP";            // "PP", "PETG" or "HIPS"
part = "all";               // "all", "lens" or "baffle"
lambda = 5.0;               // mm, 60 GHz (use 4.918 at 61 GHz)
F = 90.0;                   // mm, focal length from groove plane to patch antenna
D = 150.0;                  // mm, outer diameter of the lens plate
rim = 3.0;                  // mm, minimum outer rim width (target face side)
web = 2.0;                  // mm, thickness of the recessed (thin) zones

/* ---------------- mounting ears ---------------- */
ear_count = 4;
ear_angle_offset = 45;      // degrees, 45/135/225/315 keeps holes off the axes
ear_width = 20.0;           // mm, tangential width of an ear
ear_protrude = 16.0;        // mm, ear extension beyond plate radius
ear_hole_d = 5.5;           // mm, clearance for M5

/* ---------------- baffle + radar holder ---------------- */
baffle_wall = 2.5;          // mm, radial wall thickness at the top
holder_id = 44.0;           // mm, circular inner diameter at the feed end
module_w = 25.8;            // mm, pocket width  (LD6002 PCB is 25.0 mm)
module_l = 32.3;            // mm, pocket length (LD6002 PCB is 31.5 mm)
module_h = 24.0;            // mm, pocket depth along the optical axis
ledge = 4.0;                // mm, corner support pad size
ledge_h = 1.5;              // mm, corner support pad height
screw_d = 3.2;              // mm, clamp screw hole (M3)
screw_z_frac = 0.55;        // clamp screw height as a fraction of module_h

/* ---------------- derived values (do not edit) ---------------- */
function er_of(m) = m == "PP" ? 2.25 : m == "PETG" ? 2.6 : m == "HIPS" ? 2.5 : 2.25;

$fn = 160;

er = er_of(material);
nrefr = sqrt(er);
groove = lambda / (2 * (nrefr - 1));
T = web + groove;
plate_r = D / 2;
active_limit = plate_r - rim;

function rn(k) = sqrt(k * lambda * F + (k * k * lambda * lambda) / 4);
function zone_count(k) =
    (rn(k) <= active_limit) ? zone_count(k + 1) : k - 1;

N = zone_count(1);
R_active = rn(N);
ear_inner = R_active + 0.3;  // ears attach to the rim only, never over zones
r_top_in = holder_id / 2;
r_top_out = r_top_in + baffle_wall;

echo(str("material=", material,
         " er=", er,
         " groove=", groove, " mm",
         " T=", T, " mm",
         " N=", N,
         " R_active=", R_active, " mm",
         " rim_actual=", plate_r - R_active, " mm"));

/* ---------------- lens plate ---------------- */

module ear_2d() {
    x0 = ear_inner;
    x1 = plate_r + ear_protrude;
    translate([x0, -ear_width / 2])
        square([x1 - x0, ear_width]);
}

module ears_2d() {
    for (a = [ear_angle_offset : 360 / ear_count : ear_angle_offset + 360 - 360 / ear_count])
        rotate([0, 0, a]) ear_2d();
}

module ear_holes_2d() {
    for (a = [ear_angle_offset : 360 / ear_count : ear_angle_offset + 360 - 360 / ear_count])
        rotate([0, 0, a])
            translate([plate_r + ear_protrude / 2, 0])
                circle(d = ear_hole_d);
}

module lens_part() {
    difference() {
        union() {
            cylinder(h = T, r = plate_r);
            linear_extrude(height = T) ears_2d();
        }
        /* Even Fresnel zones are recessed by `groove` (from z=T down to z=web).
         * Thick zones = T, thin zones = web, differential phase = pi. */
        for (k = [2 : 2 : N]) {
            translate([0, 0, web])
                difference() {
                    cylinder(h = groove + 0.05, r = rn(k));
                    cylinder(h = groove + 0.10, r = rn(k - 1));
                }
        }
        translate([0, 0, -0.5])
            linear_extrude(height = T + 1.0)
                ear_holes_2d();
    }
}

/* ---------------- conical baffle + module holder ---------------- */
/* Local z=0 is the groove plane of the lens.  The module antenna face rests
 * on the four corner ledges at local z=F. */

module baffle_holder() {
    cone = difference() {
        cylinder(h = F, r1 = plate_r, r2 = r_top_out);
        translate([0, 0, -0.01])
            cylinder(h = F + 0.02, r1 = R_active, r2 = r_top_in);
    };

    sleeve = translate([0, 0, F])
        cylinder(h = module_h, r = r_top_out);

    ledges = union() {
        for (sx = [-1, 1])
            for (sy = [-1, 1])
                translate([
                    sx * (module_w / 2 - ledge / 2) - ledge / 2,
                    sy * (module_l / 2 - ledge / 2) - ledge / 2,
                    F - ledge_h
                ])
                cube([ledge, ledge, ledge_h]);
    };

    difference() {
        union() {
            cone;
            sleeve;
            ledges;
        }
        /* Rectangular pocket for the radar PCB, open at the top and into the
         * cone throat at the bottom (z = F). */
        translate([-module_w / 2, -module_l / 2, F - 0.01])
            cube([module_w, module_l, module_h + 0.11]);

        /* Cable/connector slot through the +X wall. */
        translate([module_w / 2 - 1.0, -7.0, F + 3.0])
            cube([r_top_out + 2.0, 14.0, 10.0]);

        /* M3 clamping screws through the +/-Y walls (single wall each). */
        translate([0, module_l / 2, F + module_h * screw_z_frac])
            rotate([-90, 0, 0])
                cylinder(h = r_top_out - module_l / 2 + 2.0, d = screw_d);
        translate([0, -module_l / 2, F + module_h * screw_z_frac])
            rotate([90, 0, 0])
                cylinder(h = r_top_out - module_l / 2 + 2.0, d = screw_d);
    }
}

/* ---------------- output selection ---------------- */

if (part == "lens") {
    lens_part();
} else if (part == "baffle") {
    baffle_holder();
} else {
    union() {
        lens_part();
        translate([0, 0, T]) baffle_holder();
    }
}
