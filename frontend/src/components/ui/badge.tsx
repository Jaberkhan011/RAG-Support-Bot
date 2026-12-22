import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const variants = cva("inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium", {
  variants: { variant: { default: "border-transparent bg-primary text-primary-foreground", secondary: "border-transparent bg-secondary text-secondary-foreground", outline: "text-foreground", success: "border-transparent bg-emerald-100 text-emerald-800", muted: "border-transparent bg-muted text-muted-foreground" } },
  defaultVariants: { variant: "default" },
});
export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement>, VariantProps<typeof variants> {}
export function Badge({ className, variant, ...props }: BadgeProps) { return <span data-slot="badge" className={cn(variants({ variant }), className)} {...props} />; }
