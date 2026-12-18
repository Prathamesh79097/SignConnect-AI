
package com.signconnect.dto;

public record LoginResponse(
        String message,
        Long userId,
        String fullName,
        String email,
        String token,
        String tokenType,
        long expiresIn
) {
}
