package com.signconnect.dto;

import java.time.LocalDateTime;

public record UserProfileResponse(
        Long userId,
        String fullName,
        String email,
        String role,
        LocalDateTime createdAt
) {
}