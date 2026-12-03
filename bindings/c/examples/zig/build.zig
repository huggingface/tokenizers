const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const lib_dir = b.option([]const u8, "lib_dir", "Path to directory containing libtokenizers") orelse "../../target/release";

    const tokenizers_c = b.addTranslateC(.{
        .root_source_file = b.path("../../include/tokenizers.h"),
        .target = target,
        .optimize = optimize,
    });

    const exe = b.addExecutable(.{
        .name = "tokenizers_zig_example",
        .root_module = b.createModule(.{
            .root_source_file = b.path("main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });

    exe.root_module.addImport("tokenizers", tokenizers_c.createModule());
    exe.root_module.addLibraryPath(b.path(lib_dir));
    exe.root_module.addRPath(b.path(lib_dir));
    exe.root_module.linkSystemLibrary("tokenizers", .{});

    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.addPassthruArgs();

    const run_step = b.step("run", "Run the Zig tokenizers example");
    run_step.dependOn(&run_cmd.step);
}
